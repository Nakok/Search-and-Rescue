/**
 * p2_lte.cc -- paper 2's rural LTE network in ns-3 LENA (ns-3.41), built to the paper's own specification.
 *
 * Scenario (Thesis/wimob2026.tex, Sec. "LTE Channel Model"): a 5 x 5 km search square, two eNBs 2.5 km apart on its mid-line
 * ((1250, 2500) and (3750, 2500), 35 m masts), LTE Band 20 (EARFCN DL 6300 = 806 MHz, UL 24300 = 847 MHz), 10 MHz / 50 RBs,
 * 46 dBm eNB / 23 dBm UE, proportional-fair scheduling, HARQ, X2 handover (A3-RSRP, 3 dB hysteresis, 256 ms time-to-trigger),
 * the swarm on a dedicated partition (no other users). Paper 2's code never built this: its daemon used an 8 km square, a 4 km
 * spacing, a fixed attachment and a 15 Mb/s flood whose congestion it reported as BLER.
 *
 * Propagation: 3GPP TR 36.777 Annex B, RMa-AV (aerial UEs, 10 m < h_UT <= 300 m; LOS with probability 1 above 40 m):
 *     PL = max(23.9 - 1.8 log10 h_UT, 20) log10 d_3D + 20 log10(40 pi f_c / 3),   f_c in GHz,
 * log-normal shadowing sigma_SF = 4.2 exp(-0.0046 h_UT) dB, spatially correlated (exponential, --shadow-dcor-m) and shared by the
 * uplink and downlink of a UE-eNB pair, plus the tier's EXCESS loss (terrain, foliage, airframe: --excess-db, calibrated so the
 * mean uplink SINR matches paper 2's per-tier SINR). Small-scale fading: LENA's EVA 60 km/h trace (--fading).
 *
 * The tier's other impairments sit on the controller link (PGW <-> ground controller), where paper 2 put them: one-way delay
 * (--owd-ms), rate (--bw-mbps) and independent packet loss in each direction (--loss).
 *
 * RLC: unacknowledged mode (a UDP command-and-control bearer). HARQ repairs PHY errors; what reaches the application is HARQ
 * failures, handover interruptions, radio-link failures and the controller link's loss -- the losses an application protocol sees.
 *
 * Modes
 *   --mode=trace   drones fly random 3-D waypoints at 15 m/s (altitudes 40 / 80 / 120 m, 3 m/s climb, 1.5 m/s descent);
 *                  every --probe-ms each drone sends a report-sized packet up and the controller a command-sized packet down.
 *                  Output: <out>.ul.f32 / <out>.dl.f32 float32 [n_ues][n_slots] one-way delay in ms (-1 = lost),
 *                  <out>.sec.csv  per second and drone: position, serving cell, UL / DL SINR;  <out>.json run parameters.
 *   --mode=daemon  lockstep with the Python environment (JSON lines on stdin / stdout). Each "step" message carries the drones'
 *                  positions; ns-3 advances one second during which every drone sends its report and the controller one command
 *                  per drone, with the requested protocol RUNNING IN ns-3: ACKs over the reverse path, one retransmission after
 *                  the RFC 6298 RTO (SRTT + 4 RTTVAR, alpha 1/8, beta 1/4, no 1 s floor, no back-off: paper 1), and/or one
 *                  redundant copy --fec-gap-ms after the original (packet-level repetition FEC). A message counts if it arrives
 *                  before its deadline (the next 1 s decision step).
 *
 * Build: make -C simulation/ns3          Run: simulation/ns3/build/p2_lte --PrintHelp
 */

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "ns3/applications-module.h"
#include "ns3/core-module.h"
#include "ns3/internet-module.h"
#include "ns3/lte-module.h"
#include "ns3/mobility-module.h"
#include "ns3/network-module.h"
#include "ns3/point-to-point-module.h"
#include "ns3/propagation-module.h"

using namespace ns3;
using json = nlohmann::json;

namespace
{
constexpr double WORLD_M = 5000.0;
constexpr double ENB_H = 35.0;
const double ENB_XY[2][2] = {{1250.0, 2500.0}, {3750.0, 2500.0}};

std::set<uint32_t> g_enbNodeIds;

// ------------------------------------------------------------------------------------------------ propagation
struct ShadowState
{
    double x = 0, y = 0, z = 0;
    double s = 0;     // standard-normal state
    bool init = false;
};
std::map<std::pair<uint32_t, uint32_t>, ShadowState> g_shadow;     // (ue node, eNB node), shared by UL and DL
Ptr<NormalRandomVariable> g_norm;
double g_dcor = 50.0;

class AerialRmaLoss : public PropagationLossModel
{
  public:
    static TypeId GetTypeId()
    {
        static TypeId tid = TypeId("AerialRmaLoss")
                                .SetParent<PropagationLossModel>()
                                .AddConstructor<AerialRmaLoss>()
                                .AddAttribute("Frequency", "carrier (Hz)", DoubleValue(806e6),
                                              MakeDoubleAccessor(&AerialRmaLoss::m_fc), MakeDoubleChecker<double>())
                                .AddAttribute("ExcessLoss", "tier excess loss (dB)", DoubleValue(0.0),
                                              MakeDoubleAccessor(&AerialRmaLoss::m_excess), MakeDoubleChecker<double>())
                                .AddAttribute("Shadowing", "log-normal shadowing", BooleanValue(true),
                                              MakeBooleanAccessor(&AerialRmaLoss::m_shadowing), MakeBooleanChecker());
        return tid;
    }

    double Loss(Ptr<MobilityModel> a, Ptr<MobilityModel> b) const
    {
        Ptr<Node> na = a->GetObject<Node>();
        Ptr<Node> nb = b->GetObject<Node>();
        Ptr<MobilityModel> ue = a, enb = b;
        uint32_t ueId = na ? na->GetId() : 0, enbId = nb ? nb->GetId() : 0;
        if (na && g_enbNodeIds.count(na->GetId()))
        {
            std::swap(ue, enb);
            std::swap(ueId, enbId);
        }
        const Vector pu = ue->GetPosition(), pe = enb->GetPosition();
        const double h = std::clamp(pu.z, 10.0, 300.0);
        const double d3 = std::max(CalculateDistance(pu, pe), 10.0);
        const double fcG = m_fc / 1e9;
        const double coef = std::max(23.9 - 1.8 * std::log10(h), 20.0);
        double pl = coef * std::log10(d3) + 20.0 * std::log10(40.0 * M_PI * fcG / 3.0);
        const double fspl = 20.0 * std::log10(4.0 * M_PI * d3 * m_fc / 299792458.0);
        pl = std::max(pl, fspl);
        if (m_shadowing)
        {
            auto& st = g_shadow[{ueId, enbId}];
            const double sigma = 4.2 * std::exp(-0.0046 * h);
            if (!st.init)
            {
                st.s = g_norm->GetValue();
                st.init = true;
            }
            else
            {
                const double moved = std::sqrt((pu.x - st.x) * (pu.x - st.x) + (pu.y - st.y) * (pu.y - st.y) + (pu.z - st.z) * (pu.z - st.z));
                if (moved > 0.5)
                {
                    const double rho = std::exp(-moved / g_dcor);
                    st.s = rho * st.s + std::sqrt(1.0 - rho * rho) * g_norm->GetValue();
                }
                else
                {
                    goto done;      // not moved: keep the state (and its position anchor)
                }
            }
            st.x = pu.x;
            st.y = pu.y;
            st.z = pu.z;
        done:
            pl += sigma * st.s;
        }
        return pl + m_excess;
    }

  private:
    double DoCalcRxPower(double txPowerDbm, Ptr<MobilityModel> a, Ptr<MobilityModel> b) const override
    {
        return txPowerDbm - Loss(a, b);
    }

    int64_t DoAssignStreams(int64_t) override
    {
        return 0;
    }

    double m_fc = 806e6;
    double m_excess = 0.0;
    bool m_shadowing = true;
};
NS_OBJECT_ENSURE_REGISTERED(AerialRmaLoss);

// ------------------------------------------------------------------------------------------------ network
struct Net
{
    NodeContainer enbs, ues, host;
    NetDeviceContainer enbDevs, ueDevs;
    std::vector<Ipv4Address> ueAddr;
    Ipv4Address hostAddr;
    Ptr<LteHelper> lte;
};

uint32_t g_nUes = 3;
double g_probeS = 0.02;
uint32_t g_reportB = 200, g_commandB = 100, g_ackB = 40;

// serving cell and SINR bookkeeping
std::map<std::pair<uint16_t, uint16_t>, uint32_t> g_rntiUe;    // (cellId, rnti) -> ue
std::vector<uint16_t> g_cell;
std::vector<double> g_ulSinrSum, g_dlSinrSum;
std::vector<uint32_t> g_ulSinrN, g_dlSinrN;
std::vector<uint32_t> g_handovers, g_rlf;

void OnConn(uint32_t ue, uint64_t, uint16_t cellId, uint16_t rnti)
{
    g_rntiUe[{cellId, rnti}] = ue;
    g_cell[ue] = cellId;
}
void OnHoEnd(uint32_t ue, uint64_t, uint16_t cellId, uint16_t rnti)
{
    g_rntiUe[{cellId, rnti}] = ue;
    g_cell[ue] = cellId;
    g_handovers[ue]++;
}
void OnRlf(uint32_t ue, uint64_t, uint16_t, uint16_t)
{
    g_rlf[ue]++;
}
void OnUlSinr(uint16_t cellId, uint16_t rnti, double lin, uint8_t)
{
    auto it = g_rntiUe.find({cellId, rnti});
    if (it == g_rntiUe.end() || lin <= 0)
    {
        return;
    }
    g_ulSinrSum[it->second] += 10.0 * std::log10(lin);
    g_ulSinrN[it->second]++;
}
void OnDlSinr(uint32_t ue, uint16_t, uint16_t, double, double lin, uint8_t)
{
    if (lin <= 0)
    {
        return;
    }
    g_dlSinrSum[ue] += 10.0 * std::log10(lin);
    g_dlSinrN[ue]++;
}

Net Build(uint32_t nUes, double excessDb, double lossP, double owdMs, double bwMbps, const std::string& fading, const std::string& rlc,
          bool trace)
{
    Net n;
    Config::SetDefault("ns3::LteEnbPhy::TxPower", DoubleValue(46.0));
    Config::SetDefault("ns3::LteUePhy::TxPower", DoubleValue(23.0));
    Config::SetDefault("ns3::LteEnbPhy::NoiseFigure", DoubleValue(5.0));
    Config::SetDefault("ns3::LteUePhy::NoiseFigure", DoubleValue(9.0));
    Config::SetDefault("ns3::LteEnbRrc::EpsBearerToRlcMapping",
                       EnumValue(rlc == "am" ? LteEnbRrc::RLC_AM_ALWAYS : LteEnbRrc::RLC_UM_ALWAYS));
    Config::SetDefault("ns3::LteEnbRrc::SrsPeriodicity", UintegerValue(80));       // room for up to 80 UEs per cell (default 40 is fine; explicit)

    Ptr<PointToPointEpcHelper> epc = CreateObject<PointToPointEpcHelper>();
    n.lte = CreateObject<LteHelper>();
    n.lte->SetEpcHelper(epc);
    n.lte->SetSchedulerType("ns3::PfFfMacScheduler");
    n.lte->SetPathlossModelType(AerialRmaLoss::GetTypeId());
    n.lte->SetPathlossModelAttribute("ExcessLoss", DoubleValue(excessDb));
    n.lte->SetEnbDeviceAttribute("DlBandwidth", UintegerValue(50));
    n.lte->SetEnbDeviceAttribute("UlBandwidth", UintegerValue(50));
    n.lte->SetEnbDeviceAttribute("DlEarfcn", UintegerValue(6300));
    n.lte->SetEnbDeviceAttribute("UlEarfcn", UintegerValue(24300));
    n.lte->SetHandoverAlgorithmType("ns3::A3RsrpHandoverAlgorithm");
    n.lte->SetHandoverAlgorithmAttribute("Hysteresis", DoubleValue(3.0));
    n.lte->SetHandoverAlgorithmAttribute("TimeToTrigger", TimeValue(MilliSeconds(256)));
    if (!fading.empty())
    {
        n.lte->SetFadingModel("ns3::TraceFadingLossModel");
        n.lte->SetFadingModelAttribute("TraceFilename", StringValue(fading));
        n.lte->SetFadingModelAttribute("TraceLength", TimeValue(Seconds(10.0)));
        n.lte->SetFadingModelAttribute("SamplesNum", UintegerValue(10000));
        n.lte->SetFadingModelAttribute("WindowSize", TimeValue(Seconds(0.5)));
        n.lte->SetFadingModelAttribute("RbNum", UintegerValue(100));
    }

    n.enbs.Create(2);
    n.ues.Create(nUes);
    n.host.Create(1);
    for (uint32_t i = 0; i < 2; ++i)
    {
        g_enbNodeIds.insert(n.enbs.Get(i)->GetId());
    }
    InternetStackHelper internet;
    internet.Install(n.ues);
    internet.Install(n.host);

    // controller link: the tier's delay, rate and loss
    PointToPointHelper p2p;
    p2p.SetDeviceAttribute("DataRate", DataRateValue(DataRate(static_cast<uint64_t>(bwMbps * 1e6))));
    p2p.SetChannelAttribute("Delay", TimeValue(MicroSeconds(static_cast<int64_t>(owdMs * 1000.0))));
    NetDeviceContainer inet = p2p.Install(epc->GetPgwNode(), n.host.Get(0));
    if (lossP > 0)
    {
        for (uint32_t k = 0; k < 2; ++k)
        {
            Ptr<RateErrorModel> em = CreateObject<RateErrorModel>();
            em->SetAttribute("ErrorUnit", EnumValue(RateErrorModel::ERROR_UNIT_PACKET));
            em->SetAttribute("ErrorRate", DoubleValue(lossP));
            inet.Get(k)->SetAttribute("ReceiveErrorModel", PointerValue(em));
        }
    }
    Ipv4AddressHelper ipv4;
    ipv4.SetBase("1.0.0.0", "255.0.0.0");
    Ipv4InterfaceContainer ifs = ipv4.Assign(inet);
    n.hostAddr = ifs.GetAddress(1);
    Ipv4StaticRoutingHelper routing;
    routing.GetStaticRouting(n.host.Get(0)->GetObject<Ipv4>())->AddNetworkRouteTo(Ipv4Address("7.0.0.0"), Ipv4Mask("255.0.0.0"), 1);

    MobilityHelper em;
    em.SetMobilityModel("ns3::ConstantPositionMobilityModel");
    em.Install(n.enbs);
    for (uint32_t i = 0; i < 2; ++i)
    {
        n.enbs.Get(i)->GetObject<MobilityModel>()->SetPosition(Vector(ENB_XY[i][0], ENB_XY[i][1], ENB_H));
    }
    MobilityHelper um;
    um.SetMobilityModel(trace ? "ns3::WaypointMobilityModel" : "ns3::ConstantVelocityMobilityModel");
    um.Install(n.ues);

    n.enbDevs = n.lte->InstallEnbDevice(n.enbs);
    n.ueDevs = n.lte->InstallUeDevice(n.ues);
    // per-direction carrier for the path loss
    for (auto [ch, fc] : {std::pair<Ptr<SpectrumChannel>, double>{n.lte->GetDownlinkSpectrumChannel(), 806e6},
                          std::pair<Ptr<SpectrumChannel>, double>{n.lte->GetUplinkSpectrumChannel(), 847e6}})
    {
        Ptr<AerialRmaLoss> m = DynamicCast<AerialRmaLoss>(ch->GetPropagationLossModel());
        NS_ABORT_MSG_IF(!m, "path loss model is not AerialRmaLoss");
        m->SetAttribute("Frequency", DoubleValue(fc));
    }
    n.lte->AddX2Interface(n.enbs);

    Ipv4InterfaceContainer ueIfs = epc->AssignUeIpv4Address(NetDeviceContainer(n.ueDevs));
    for (uint32_t i = 0; i < nUes; ++i)
    {
        n.ueAddr.push_back(ueIfs.GetAddress(i));
        routing.GetStaticRouting(n.ues.Get(i)->GetObject<Ipv4>())->SetDefaultRoute(epc->GetUeDefaultGatewayAddress(), 1);
    }
    g_cell.assign(nUes, 0);
    g_ulSinrSum.assign(nUes, 0);
    g_dlSinrSum.assign(nUes, 0);
    g_ulSinrN.assign(nUes, 0);
    g_dlSinrN.assign(nUes, 0);
    g_handovers.assign(nUes, 0);
    g_rlf.assign(nUes, 0);
    return n;
}

void Attach(Net& n)
{
    n.lte->AttachToClosestEnb(n.ueDevs, n.enbDevs);
    for (uint32_t i = 0; i < n.ueDevs.GetN(); ++i)
    {
        Ptr<LteUeNetDevice> d = n.ueDevs.Get(i)->GetObject<LteUeNetDevice>();
        d->GetRrc()->TraceConnectWithoutContext("ConnectionEstablished", MakeBoundCallback(&OnConn, i));
        d->GetRrc()->TraceConnectWithoutContext("HandoverEndOk", MakeBoundCallback(&OnHoEnd, i));
        d->GetRrc()->TraceConnectWithoutContext("RadioLinkFailure", MakeBoundCallback(&OnRlf, i));
        d->GetPhy()->TraceConnectWithoutContext("ReportCurrentCellRsrpSinr", MakeBoundCallback(&OnDlSinr, i));
    }
    for (uint32_t e = 0; e < n.enbDevs.GetN(); ++e)
    {
        n.enbDevs.Get(e)->GetObject<LteEnbNetDevice>()->GetPhy()->TraceConnectWithoutContext("ReportUeSinr", MakeCallback(&OnUlSinr));
    }
}

uint32_t SeqOf(Ptr<Packet> p, uint8_t* kind = nullptr)
{
    SeqTsHeader h;
    p->RemoveHeader(h);
    if (kind)
    {
        uint8_t b = 0;
        p->CopyData(&b, 1);
        *kind = b;
    }
    return h.GetSeq();
}

Ptr<Packet> MakePacket(uint32_t seq, uint32_t size, uint8_t kind = 0)
{
    SeqTsHeader h;
    h.SetSeq(seq);
    const uint32_t body = std::max<uint32_t>(size, h.GetSerializedSize() + 1) - h.GetSerializedSize();
    std::vector<uint8_t> buf(body, 0);
    buf[0] = kind;
    Ptr<Packet> p = Create<Packet>(buf.data(), body);
    p->AddHeader(h);
    return p;
}

// ------------------------------------------------------------------------------------------------ trace mode
constexpr uint16_t P_UL = 9000, P_DL = 9100;
std::vector<std::vector<float>> g_ulLat, g_dlLat;
std::vector<std::vector<double>> g_ulSend, g_dlSend;
std::vector<Ptr<Socket>> g_ueSock, g_hostSock;
double g_t0 = 3.0, g_tEnd = 0;

void ProbeUl(Net* n, uint32_t ue)
{
    const double now = Simulator::Now().GetSeconds();
    if (now >= g_tEnd)
    {
        return;
    }
    const uint32_t seq = g_ulSend[ue].size();
    g_ulSend[ue].push_back(now);
    g_ulLat[ue].push_back(-1.0f);
    g_ueSock[ue]->SendTo(MakePacket(seq, g_reportB), 0, InetSocketAddress(n->hostAddr, P_UL + ue));
    Simulator::Schedule(Seconds(g_probeS), &ProbeUl, n, ue);
}
void ProbeDl(Net* n, uint32_t ue)
{
    const double now = Simulator::Now().GetSeconds();
    if (now >= g_tEnd)
    {
        return;
    }
    const uint32_t seq = g_dlSend[ue].size();
    g_dlSend[ue].push_back(now);
    g_dlLat[ue].push_back(-1.0f);
    g_hostSock[ue]->SendTo(MakePacket(seq, g_commandB), 0, InetSocketAddress(n->ueAddr[ue], P_DL + ue));
    Simulator::Schedule(Seconds(g_probeS), &ProbeDl, n, ue);
}
void RecvProbe(bool ul, uint32_t ue, Ptr<Socket> s)
{
    Address from;
    while (Ptr<Packet> p = s->RecvFrom(from))
    {
        const uint32_t seq = SeqOf(p);
        auto& lat = ul ? g_ulLat[ue] : g_dlLat[ue];
        auto& snd = ul ? g_ulSend[ue] : g_dlSend[ue];
        if (seq < lat.size() && lat[seq] < 0)
        {
            lat[seq] = static_cast<float>((Simulator::Now().GetSeconds() - snd[seq]) * 1000.0);
        }
    }
}

struct SecRow
{
    double x, y, z, ulSinr, dlSinr;
    uint16_t cell;
};
std::vector<std::vector<SecRow>> g_sec;

void SampleSecond(Net* n)
{
    for (uint32_t u = 0; u < g_nUes; ++u)
    {
        const Vector p = n->ues.Get(u)->GetObject<MobilityModel>()->GetPosition();
        SecRow r{p.x, p.y, p.z, g_ulSinrN[u] ? g_ulSinrSum[u] / g_ulSinrN[u] : NAN, g_dlSinrN[u] ? g_dlSinrSum[u] / g_dlSinrN[u] : NAN, g_cell[u]};
        g_sec[u].push_back(r);
        g_ulSinrSum[u] = g_dlSinrSum[u] = 0;
        g_ulSinrN[u] = g_dlSinrN[u] = 0;
    }
    if (Simulator::Now().GetSeconds() + 1.0 < g_tEnd + 1e-9)
    {
        Simulator::Schedule(Seconds(1.0), &SampleSecond, n);
    }
}

// random 3-D waypoints at drone speeds: 15 m/s horizontal, 3 m/s climb, 1.5 m/s descent, altitudes 40 / 80 / 120 m
void PlanFlight(Ptr<WaypointMobilityModel> m, Ptr<UniformRandomVariable> u, double tEnd)
{
    const double alts[3] = {40.0, 80.0, 120.0};
    double t = 0, x = 2500 + (u->GetValue() - 0.5) * 30, y = 2500 + (u->GetValue() - 0.5) * 30, z = alts[u->GetInteger(0, 2)];
    m->AddWaypoint(Waypoint(Seconds(t), Vector(x, y, z)));
    while (t < tEnd)
    {
        const double nx = u->GetValue() * WORLD_M, ny = u->GetValue() * WORLD_M, nz = alts[u->GetInteger(0, 2)];
        const double th = std::hypot(nx - x, ny - y) / 15.0;
        const double tv = nz > z ? (nz - z) / 3.0 : (z - nz) / 1.5;
        t += std::max({th, tv, 1.0});
        x = nx;
        y = ny;
        z = nz;
        m->AddWaypoint(Waypoint(Seconds(t), Vector(x, y, z)));
    }
}

int RunTrace(Net& n, double duration, uint32_t seed, const std::string& out)
{
    g_tEnd = g_t0 + duration;
    Ptr<UniformRandomVariable> u = CreateObject<UniformRandomVariable>();
    for (uint32_t i = 0; i < g_nUes; ++i)
    {
        PlanFlight(n.ues.Get(i)->GetObject<WaypointMobilityModel>(), u, g_tEnd + 5);
    }
    Attach(n);
    g_ulLat.assign(g_nUes, {});
    g_dlLat.assign(g_nUes, {});
    g_ulSend.assign(g_nUes, {});
    g_dlSend.assign(g_nUes, {});
    g_sec.assign(g_nUes, {});
    for (uint32_t i = 0; i < g_nUes; ++i)
    {
        Ptr<Socket> rx = Socket::CreateSocket(n.host.Get(0), UdpSocketFactory::GetTypeId());
        rx->Bind(InetSocketAddress(Ipv4Address::GetAny(), P_UL + i));
        rx->SetRecvCallback(MakeBoundCallback(&RecvProbe, true, i));
        Ptr<Socket> urx = Socket::CreateSocket(n.ues.Get(i), UdpSocketFactory::GetTypeId());
        urx->Bind(InetSocketAddress(Ipv4Address::GetAny(), P_DL + i));
        urx->SetRecvCallback(MakeBoundCallback(&RecvProbe, false, i));
        g_ueSock.push_back(Socket::CreateSocket(n.ues.Get(i), UdpSocketFactory::GetTypeId()));
        g_hostSock.push_back(Socket::CreateSocket(n.host.Get(0), UdpSocketFactory::GetTypeId()));
        // drones are not synchronised: each probe stream starts at its own offset inside the first slot
        const double off = g_probeS * (i + 0.5) / g_nUes;
        Simulator::Schedule(Seconds(g_t0 + off), &ProbeUl, &n, i);
        Simulator::Schedule(Seconds(g_t0 + off + 0.5 * g_probeS / g_nUes), &ProbeDl, &n, i);
    }
    Simulator::Schedule(Seconds(g_t0), &SampleSecond, &n);
    Simulator::Stop(Seconds(g_tEnd + 2.0));
    Simulator::Run();

    const uint32_t slots = static_cast<uint32_t>(std::llround(duration / g_probeS));
    for (const char* dir : {"ul", "dl"})
    {
        std::ofstream f(out + "." + dir + ".f32", std::ios::binary);
        for (uint32_t i = 0; i < g_nUes; ++i)
        {
            auto& v = (std::string(dir) == "ul") ? g_ulLat[i] : g_dlLat[i];
            v.resize(slots, -1.0f);
            f.write(reinterpret_cast<const char*>(v.data()), slots * sizeof(float));
        }
    }
    std::ofstream s(out + ".sec.csv");
    s << "ue,sec,x,y,z,cell,ul_sinr_db,dl_sinr_db\n" << std::fixed << std::setprecision(2);
    for (uint32_t i = 0; i < g_nUes; ++i)
    {
        for (size_t k = 0; k < g_sec[i].size(); ++k)
        {
            const auto& r = g_sec[i][k];
            s << i << ',' << k << ',' << r.x << ',' << r.y << ',' << r.z << ',' << r.cell << ',' << r.ulSinr << ',' << r.dlSinr << '\n';
        }
    }
    uint32_t ho = 0, rlf = 0;
    for (uint32_t i = 0; i < g_nUes; ++i)
    {
        ho += g_handovers[i];
        rlf += g_rlf[i];
    }
    std::ofstream js(out + ".json");
    js << json{{"slots", slots}, {"probe_s", g_probeS}, {"n_ues", g_nUes}, {"duration_s", duration}, {"seed", seed}, {"handovers", ho}, {"rlf", rlf},
               {"report_bytes", g_reportB}, {"command_bytes", g_commandB}, {"ns3", "3.41"}}
              .dump()
       << "\n";
    Simulator::Destroy();
    return 0;
}

// ------------------------------------------------------------------------------------------------ daemon mode (lockstep)
constexpr uint16_t D_UL = 7000, D_DL = 7100, A_UL = 7200, A_DL = 7300;      // data up / data down / ack up (to host) / ack down (to UE)
struct Rto
{
    double srtt = -1, rttvar = 0;
    double Get() const
    {
        return srtt < 0 ? 1.0 : srtt + std::max(0.001, 4.0 * rttvar);     // RFC 6298 (initial 1 s); granularity 1 ms; no floor, no back-off
    }
    void Sample(double r)
    {
        if (srtt < 0)
        {
            srtt = r;
            rttvar = r / 2.0;
        }
        else
        {
            rttvar = 0.75 * rttvar + 0.25 * std::abs(srtt - r);
            srtt = 0.875 * srtt + 0.125 * r;
        }
    }
};
struct Msg
{
    uint32_t ue = 0;
    bool up = true;
    double t0 = 0, deadline = 0, tDeliv = -1;
    bool acked = false, retried = false, arq = false;
    int tx = 0;
    EventId timer;
};
std::vector<Msg> g_msgs;
std::vector<Rto> g_rtoUp, g_rtoDown;     // up: the drone's estimator for its reports; down: the controller's for its commands
std::vector<Ptr<Socket>> g_dUe, g_dHost;
Net* g_net = nullptr;
double g_fecGap = 0.02;

void SendCopy(uint32_t id)
{
    Msg& m = g_msgs[id];
    m.tx++;
    if (m.up)
    {
        g_dUe[m.ue]->SendTo(MakePacket(id, g_reportB, 0), 0, InetSocketAddress(g_net->hostAddr, D_UL + m.ue));
    }
    else
    {
        g_dHost[m.ue]->SendTo(MakePacket(id, g_commandB, 0), 0, InetSocketAddress(g_net->ueAddr[m.ue], D_DL + m.ue));
    }
}
void OnTimer(uint32_t id)
{
    Msg& m = g_msgs[id];
    if (!m.acked && Simulator::Now().GetSeconds() < m.deadline)
    {
        m.retried = true;
        SendCopy(id);
    }
}
void Launch(uint32_t id, bool fec)
{
    Msg& m = g_msgs[id];
    SendCopy(id);
    if (m.arq)
    {
        const double rto = (m.up ? g_rtoUp : g_rtoDown)[m.ue].Get();
        m.timer = Simulator::Schedule(Seconds(rto), &OnTimer, id);
    }
    if (fec)
    {
        Simulator::Schedule(Seconds(g_fecGap), &SendCopy, id);
    }
}
void RecvData(bool up, uint32_t ue, Ptr<Socket> s)
{
    Address from;
    while (Ptr<Packet> p = s->RecvFrom(from))
    {
        const uint32_t id = SeqOf(p);
        if (id >= g_msgs.size())
        {
            continue;
        }
        Msg& m = g_msgs[id];
        const double now = Simulator::Now().GetSeconds();
        if (m.tDeliv < 0 && now <= m.deadline)
        {
            m.tDeliv = now;
        }
        if (m.arq)      // the receiver ACKs every copy it gets (the sender may have retransmitted because an ACK was lost)
        {
            if (up)
            {
                g_dHost[ue]->SendTo(MakePacket(id, g_ackB, 1), 0, InetSocketAddress(g_net->ueAddr[ue], A_DL + ue));
            }
            else
            {
                g_dUe[ue]->SendTo(MakePacket(id, g_ackB, 1), 0, InetSocketAddress(g_net->hostAddr, A_UL + ue));
            }
        }
    }
}
void RecvAck(uint32_t /*ue*/, Ptr<Socket> s)
{
    Address from;
    while (Ptr<Packet> p = s->RecvFrom(from))
    {
        const uint32_t id = SeqOf(p);
        if (id >= g_msgs.size())
        {
            continue;
        }
        Msg& m = g_msgs[id];
        if (m.acked)
        {
            continue;
        }
        m.acked = true;
        Simulator::Cancel(m.timer);
        if (!m.retried)        // Karn: no RTT sample from a retransmitted message
        {
            (m.up ? g_rtoUp : g_rtoDown)[m.ue].Sample(Simulator::Now().GetSeconds() - m.t0);
        }
    }
}

int RunDaemon(Net& n)
{
    g_net = &n;
    Attach(n);
    g_rtoUp.assign(g_nUes, {});
    g_rtoDown.assign(g_nUes, {});
    for (uint32_t i = 0; i < g_nUes; ++i)
    {
        n.ues.Get(i)->GetObject<MobilityModel>()->SetPosition(Vector(2500, 2500, 120));
        for (auto [node, port, cb] : {std::tuple<Ptr<Node>, uint16_t, int>{n.host.Get(0), D_UL, 0}, {n.ues.Get(i), D_DL, 1},
                                      {n.host.Get(0), A_UL, 2}, {n.ues.Get(i), A_DL, 3}})
        {
            Ptr<Socket> rx = Socket::CreateSocket(node, UdpSocketFactory::GetTypeId());
            rx->Bind(InetSocketAddress(Ipv4Address::GetAny(), port + i));
            if (cb < 2)
            {
                rx->SetRecvCallback(MakeBoundCallback(&RecvData, cb == 0, i));
            }
            else
            {
                rx->SetRecvCallback(MakeBoundCallback(&RecvAck, i));
            }
        }
        g_dUe.push_back(Socket::CreateSocket(n.ues.Get(i), UdpSocketFactory::GetTypeId()));
        g_dHost.push_back(Socket::CreateSocket(n.host.Get(0), UdpSocketFactory::GetTypeId()));
    }
    // attach and settle (RRC connection, first CQI) before the mission's first second
    Simulator::Stop(Seconds(g_t0));
    Simulator::Run();
    std::cout << json{{"ready", true}, {"t", Simulator::Now().GetSeconds()}}.dump() << std::endl;

    std::string line;
    std::vector<Vector> prev(g_nUes, Vector(2500, 2500, 120));
    while (std::getline(std::cin, line))
    {
        json req = json::parse(line, nullptr, false);
        if (req.is_discarded() || req.value("cmd", "") == "quit")
        {
            break;
        }
        const double t = Simulator::Now().GetSeconds();
        const auto pos = req.at("pos");
        const bool obsArq = req.value("obs_arq", false), cmdArq = req.value("cmd_arq", false), fec = req.value("fec", false);
        std::vector<bool> report(g_nUes, false), command(g_nUes, false);
        for (uint32_t i = 0; i < g_nUes; ++i)
        {
            Vector p(pos[i][0].get<double>(), pos[i][1].get<double>(), pos[i][2].get<double>());
            Ptr<ConstantVelocityMobilityModel> m = n.ues.Get(i)->GetObject<ConstantVelocityMobilityModel>();
            m->SetPosition(p);
            m->SetVelocity(Vector(p.x - prev[i].x, p.y - prev[i].y, p.z - prev[i].z));   // the last second's motion, carried through this one
            prev[i] = p;
            report[i] = req.at("reports")[i].get<bool>();
            command[i] = req.at("commands")[i].get<bool>();
        }
        std::vector<int> repId(g_nUes, -1), cmdId(g_nUes, -1);
        for (uint32_t i = 0; i < g_nUes; ++i)
        {
            const double off = 0.001 + 0.003 * i;    // drones are not synchronised to the millisecond
            for (int k = 0; k < 2; ++k)
            {
                if (!(k == 0 ? report[i] : command[i]))
                {
                    continue;
                }
                Msg m;
                m.ue = i;
                m.up = (k == 0);
                m.t0 = t + off;
                m.deadline = t + 1.0;
                m.arq = m.up ? obsArq : cmdArq;
                g_msgs.push_back(m);
                const uint32_t id = g_msgs.size() - 1;
                (k == 0 ? repId : cmdId)[i] = static_cast<int>(id);
                Simulator::Schedule(Seconds(off), &Launch, id, fec);
            }
        }
        Simulator::Stop(Seconds(1.0));
        Simulator::Run();
        json out;
        out["t"] = t;
        for (const char* key : {"reports", "commands"})
        {
            json arr = json::array();
            for (uint32_t i = 0; i < g_nUes; ++i)
            {
                const int id = (std::string(key) == "reports") ? repId[i] : cmdId[i];
                if (id < 0)
                {
                    arr.push_back(nullptr);
                    continue;
                }
                const Msg& m = g_msgs[id];
                arr.push_back({{"ok", m.tDeliv >= 0}, {"lat_ms", m.tDeliv >= 0 ? (m.tDeliv - m.t0) * 1000.0 : -1.0}, {"tx", m.tx}});
            }
            out[key] = arr;
        }
        json cells = json::array(), ul = json::array(), dl = json::array();
        for (uint32_t i = 0; i < g_nUes; ++i)
        {
            cells.push_back(g_cell[i]);
            ul.push_back(g_ulSinrN[i] ? g_ulSinrSum[i] / g_ulSinrN[i] : 0.0);
            dl.push_back(g_dlSinrN[i] ? g_dlSinrSum[i] / g_dlSinrN[i] : 0.0);
            g_ulSinrSum[i] = g_dlSinrSum[i] = 0;
            g_ulSinrN[i] = g_dlSinrN[i] = 0;
        }
        out["cell"] = cells;
        out["ul_sinr_db"] = ul;
        out["dl_sinr_db"] = dl;
        std::cout << out.dump() << std::endl;
    }
    Simulator::Destroy();
    return 0;
}
} // namespace

int main(int argc, char* argv[])
{
    std::string mode = "trace", out = "/tmp/p2_lte", fading = "", rlc = "um";
    double excessDb = 0, lossP = 0, owdMs = 1, bwMbps = 100, duration = 600, probeMs = 20, fecGapMs = 20;
    uint32_t seed = 1, run = 1;
    CommandLine cmd(__FILE__);
    cmd.AddValue("mode", "trace | daemon", mode);
    cmd.AddValue("n-ues", "drones", g_nUes);
    cmd.AddValue("excess-db", "tier excess path loss (dB)", excessDb);
    cmd.AddValue("loss", "controller-link packet loss per direction", lossP);
    cmd.AddValue("owd-ms", "controller-link one-way delay (ms)", owdMs);
    cmd.AddValue("bw-mbps", "controller-link rate (Mb/s)", bwMbps);
    cmd.AddValue("fading", "LENA fading trace (.fad); empty = none", fading);
    cmd.AddValue("rlc", "um | am", rlc);
    cmd.AddValue("shadow-dcor-m", "shadowing decorrelation distance (m)", g_dcor);
    cmd.AddValue("duration", "trace mode: seconds of traffic", duration);
    cmd.AddValue("probe-ms", "trace mode: probe period (ms)", probeMs);
    cmd.AddValue("report-bytes", "uplink report size", g_reportB);
    cmd.AddValue("command-bytes", "downlink command size", g_commandB);
    cmd.AddValue("ack-bytes", "ACK size", g_ackB);
    cmd.AddValue("fec-gap-ms", "daemon mode: delay of the redundant copy (ms)", fecGapMs);
    cmd.AddValue("seed", "RNG seed", seed);
    cmd.AddValue("run", "RNG run", run);
    cmd.AddValue("out", "trace mode: output prefix", out);
    cmd.Parse(argc, argv);
    g_probeS = probeMs / 1000.0;
    g_fecGap = fecGapMs / 1000.0;
    RngSeedManager::SetSeed(seed);
    RngSeedManager::SetRun(run);
    g_norm = CreateObject<NormalRandomVariable>();
    g_norm->SetAttribute("Mean", DoubleValue(0.0));
    g_norm->SetAttribute("Variance", DoubleValue(1.0));
    Net n = Build(g_nUes, excessDb, lossP, owdMs, bwMbps, fading, rlc, mode == "trace");
    if (mode == "trace")
    {
        return RunTrace(n, duration, seed, out);
    }
    if (mode == "daemon")
    {
        return RunDaemon(n);
    }
    std::cerr << "unknown --mode " << mode << "\n";
    return 2;
}
