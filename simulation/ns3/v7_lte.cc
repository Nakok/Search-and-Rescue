/**
 * v7_lte.cc -- a realistic rural LTE network for a camera-carrying drone swarm in ns-3 LENA (ns-3.41). docs/paper3_v7_plan.md.
 *
 * What is modelled, and why (each item is an assumption stated once, here):
 *
 * NETWORK
 *   Sites: paper 2's two serving eNBs ((1250, 2500), (3750, 2500), 35 m masts) plus their neighbours on the same 2.5 km grid in x, with rows
 *   5 km above and below the mid-line (y = -2500, 2500, 7500; x = -1250, 1250, 3750, 6250): 12 omnidirectional cells (--sites 2 = paper 2's
 *   two). The square's edges (y = 0, 5000) are then real cell edges, and the layout keeps the mirror axes x = 2500 and y = 2500 the bank folds.
 *   Band 20 (EARFCN 6300 / 24300, 806 / 847 MHz), 10 MHz (50 RB), eNB 46 dBm, UE 23 dBm, noise figures 5 / 9 dB, proportional fair scheduler,
 *   A3-RSRP handover (3 dB hysteresis, 320 ms time to trigger), X2 between all sites.
 *   Background load (--bg-ues-per-site, --bg-ul-kbps, --bg-dl-kbps): ground users (1.5 m) at random places in every cell with Poisson UDP
 *   traffic both ways. A rural cell is not empty, and its users' uplink is the interference an aerial UE's serving cell hears.
 *   Uplink power control: full path-loss compensation, P0_PUSCH = -85 dBm, alpha = 1 (--p0-dbm, --alpha). Measured 2026-11-26: with
 *   fractional control (alpha 0.8, P0 -90) an aerial UE in line of sight never exceeds ~8 dB uplink SINR, so paper 2's tiers (23 / 14.7 / 7.1 /
 *   -6.6 dB) cannot be reproduced; alpha = 0.8 is a sensitivity case.
 *   RLC UM, transmit buffer --rlc-buffer-kb (default 300 kB, a UE modem's order of magnitude; LENA's default 10 kB) and a discard timer
 *   (--discard-ms, default 1,500 ms). Radio-link failure detection on (Qout -5 dB / Qin -3.9 dB, T310 1 s, N310 6), LENA defaults.
 *   Backhaul (PGW -> ground controller over the internet + VPN): --backhaul-owd-ms 15, --backhaul-mbps 1000, no injected loss. Paper 2's
 *   tier impairments (iid loss, a 3-15 Mb/s cap on this link) only with --paper2-loss / --paper2-bw (the comparison mode).
 *
 * PROPAGATION
 *   Aerial UE (h > 10 m): 3GPP TR 36.777 RMa-AV (LOS above 40 m), shadowing sigma 4.2 exp(-0.0046 h) dB, spatially correlated, plus the tier's
 *   excess loss (--excess-db, calibrated to paper 2's per-tier SINR). Ground UE: 3GPP TR 38.901 RMa (LOS probability exp(-(d2D - 10)/1000),
 *   drawn once per link; shadowing 4 dB LOS / 8 dB NLOS). Fast fading: --fading (default the RMa LOS Rician trace, fading/make_rician_trace.py).
 *
 * TRAFFIC (per drone; sizes are application bytes; every packet also carries a WireGuard tunnel: 60 B = 32 B WG + 28 B inner IP/UDP, plus the
 * outer IP/UDP ns-3 adds)
 *   ONE bearer per drone (the default, QCI 9): a commercial SIM has no priority bearer, so MAVLink shares the modem's queue with the frames.
 *   Uplink: CAMERA FRAMES at --fps, size lognormal(--frame-mu, --frame-sigma) bytes (measured on VisDrone at 4.5 cm/px,
 *     data/v7/frame_sizes.json), cut into chunks of --chunk-b payload + a 24 B header. The relay keeps ONE frame in flight: a new frame is
 *     skipped while the last one has no receiver report yet (and is younger than 2 x the smoothed transfer time + 0.2 s, at most
 *     --frame-timeout-s). The relay PACES the chunks (--pacing, default on; MAVLink is never held back) with a delay-based rate controller
 *     (GCC / NADA style, simplified): every 250 ms the controller reports the bytes it received, over what active span, and the queueing delay
 *     (one-way delay above its running minimum); the relay probes up 8 % while the queue is under 50 ms and it had data, drops to 0.85 x the
 *     active received rate above 150 ms, x 0.7 when nothing arrived, x 0.5 per 0.5 s without feedback; 64 kb/s .. 20 Mb/s. A frame the
 *     controller reports decoded stops its remaining parity at the relay. The modem queue -- which MAVLink waits
 *     in -- stays short. --pacing 0 is a naive relay that writes each frame into the modem at once. Transport (--transport):
 *       none       the chunks, once;
 *       fec        + MDS block parity: blocks of 24 data chunks + ceil(r * 24) parity, r = --fec-ratio; a block decodes from any 24 of them;
 *       repair     + selective NACK: the receiver asks for every missing packet of each undecodable block when the stream stalls (no
 *                  arrival for max(30 ms, 4 x the mean gap)), at most --repair-rounds times, before the frame timeout;
 *       fecrepair  both, fixed parity;
 *       adaptive   both, with ADAPTIVE parity r = clamp(2 x loss + 0.05, 0.10, 0.50) from the receiver reports' chunk loss (EWMA 0.3): the
 *                  transport a fielded system would ship (the policy trains with it; the four paper-1 arms are evaluation settings).
 *     The receiver reports every frame (decoded or given up): that report is the relay's flow control in every arm.
 *   Uplink: MAVLink 2 telemetry at PX4's usual rates: HEARTBEAT 1 Hz (21 B), GLOBAL_POSITION_INT 5 Hz (40 B), ATTITUDE 5 Hz
 *     (40 B), SYS_STATUS 1 Hz (43 B), BATTERY_STATUS 1 Hz (54 B), GPS_RAW_INT 1 Hz (42 B); the drone's answers in a mission upload.
 *   Downlink: a MISSION UPLOAD when the controller assigns a drone a cell to search: its sweep (--mission-items 10 waypoints) by the MAVLink mission
 *     protocol + MAV_CMD_MISSION_START, k + 2 request/answer exchanges (see Upload); --cmd-arq = with the protocol's retries (paper 1's "action"
 *     arm), without = each message once; GCS HEARTBEAT 1 Hz (21 B, PX4's datalink-loss detector); frame reports (20 B), the pacing feedback every
 *     250 ms (24 B), NACKs (16 B + 2 B per packet asked for).
 *   The radio: LENA's PDCCH error model is OFF by default (--ctrl-error): it has no aggregation-level adaptation and every cell's control region
 *     interferes at full power every TTI, which lost ~7 % of small downlink packets at 7-25 dB mean DL SINR with 12 masts in view.
 *
 * MODES
 *   --mode=trace   drones fly survey-like paths at 120 m (straight full-width tracks, random waypoints, hovers) at 15 m/s for --duration s.
 *                  In trace mode uploads are PROBES: every second each drone starts one upload with retries and one without, so a bank can replay
 *                  either arm's upload in any second. Output: <out>.frames.csv, <out>.telem.f32, <out>.mission_{arq,none,rtx}.f32, <out>.hb.f32,
 *                  <out>.sec.csv, <out>.json.
 *   --mode=daemon  lockstep with the environment (JSON lines). Each step carries the drones' positions, which are airborne, which get a new
 *                  command; ns-3 advances one second; the reply lists what was delivered in that second (frames with capture and completion
 *                  times, the newest position report's age, uploads resolved (completed or failed), the GCS heartbeat's age, SINR, cell).
 *
 * Build: make -C simulation/ns3      Run: simulation/ns3/build/v7_lte --PrintHelp
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <deque>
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
#include "ns3/spectrum-module.h"
#include "ns3/non-communicating-net-device.h"

using namespace ns3;
using json = nlohmann::json;

namespace
{
constexpr double WORLD_M = 5000.0, ENB_H = 35.0, SURVEY_Z = 120.0, BG_H = 1.5;
constexpr uint32_t TUN = 60;                       // WireGuard 32 B + inner IP/UDP 28 B, on top of the outer IP/UDP ns-3 adds
constexpr uint32_t CHUNK_HDR = 24, BLOCK = 24;
constexpr uint16_t P_FRAME = 5000, P_C2 = 5100, P_UE_C2 = 4000, P_BG_UL = 6000, P_BG_DL = 6100;

// ------------------------------------------------------------------------------------------------ options
struct Opt
{
    std::string mode = "trace", out = "/tmp/v7_lte", fading, transport = "adaptive";
    uint32_t nUes = 3, sites = 12, bgPerSite = 3, seed = 1, run = 1, repairRounds = 2, rlcKb = 300, discardMs = 1500;
    double excessDb = 0, duration = 600, fps = 1.0, frameMu = 12.0751, frameSigma = 0.269, chunkB = 1368, fecRatio = 0.25, frameTimeout = 5.0;
    double bgUlKbps = 500, bgDlKbps = 2000, p0 = -85, alpha = 1.0, tttMs = 320, hystDb = 3, owdMs = 15, bwMbps = 1000;
    double paper2Loss = 0, paper2Bw = 0, dcor = 50, nbUlLoad = 0.4, nbDlLoad = 0.4;
    std::string neighbours = "waveform";
    uint32_t nbUlUsers = 3;
    bool cmdArq = true, idealRrc = true, pacing = true, ctrlError = false;
    uint32_t missionItems = 10, missionRetries = 5;
    double missionRetryS = 0.25, missionWaitS = 1.5;
    double paceInitMbps = 2.0, paceGain = 1.25;
} O;

std::set<uint32_t> g_enbNodeIds, g_bgNodeIds;
std::vector<std::array<double, 2>> g_sites;

// ------------------------------------------------------------------------------------------------ propagation
struct LinkState
{
    double x = 0, y = 0, z = 0, s = 0;
    bool init = false, los = true;
};
std::map<std::pair<uint32_t, uint32_t>, LinkState> g_link;      // (ue node, eNB node): shared by UL and DL
Ptr<NormalRandomVariable> g_norm;
Ptr<UniformRandomVariable> g_uni;
Ptr<ExponentialRandomVariable> g_exp;      // mean 1

class V7Loss : public PropagationLossModel
{
  public:
    static TypeId GetTypeId()
    {
        static TypeId tid = TypeId("V7Loss")
                                .SetParent<PropagationLossModel>()
                                .AddConstructor<V7Loss>()
                                .AddAttribute("Frequency", "carrier (Hz)", DoubleValue(806e6), MakeDoubleAccessor(&V7Loss::m_fc),
                                              MakeDoubleChecker<double>())
                                .AddAttribute("ExcessLoss", "tier excess loss for aerial UEs (dB)", DoubleValue(0.0),
                                              MakeDoubleAccessor(&V7Loss::m_excess), MakeDoubleChecker<double>());
        return tid;
    }

    double Loss(Ptr<MobilityModel> a, Ptr<MobilityModel> b) const
    {
        Ptr<Node> na = a->GetObject<Node>(), nb = b->GetObject<Node>();
        Ptr<MobilityModel> ue = a, enb = b;
        uint32_t ueId = na ? na->GetId() : 0, enbId = nb ? nb->GetId() : 0;
        if (na && g_enbNodeIds.count(na->GetId()))
        {
            std::swap(ue, enb);
            std::swap(ueId, enbId);
        }
        const Vector pu = ue->GetPosition(), pe = enb->GetPosition();
        const double fcG = m_fc / 1e9;
        const double d3 = std::max(CalculateDistance(pu, pe), 10.0);
        const double d2 = std::max(std::hypot(pu.x - pe.x, pu.y - pe.y), 10.0);
        auto& st = g_link[{ueId, enbId}];
        double pl, sigma;
        const bool ground = pu.z < 10.0;
        if (!st.init)
        {
            st.los = ground ? (g_uni->GetValue() < std::exp(-(d2 - 10.0) / 1000.0)) : true;
        }
        if (!ground)
        {
            // TR 36.777 RMa-AV (LOS for h > 40 m; the swarm flies at 120 m)
            const double h = std::clamp(pu.z, 10.0, 300.0);
            pl = std::max(23.9 - 1.8 * std::log10(h), 20.0) * std::log10(d3) + 20.0 * std::log10(40.0 * M_PI * fcG / 3.0);
            pl = std::max(pl, 20.0 * std::log10(4.0 * M_PI * d3 * m_fc / 299792458.0));
            sigma = 4.2 * std::exp(-0.0046 * h);
        }
        else
        {
            // TR 38.901 RMa, h_BS 35 m, h_UT 1.5 m, W = 20 m, h = 5 m (LOS: PL1 below the breakpoint distance d_BP = 2 pi h_BS h_UT f_c / c, PL2 beyond)
            const double hb = ENB_H, hu = BG_H, h = 5.0, W = 20.0;
            auto pl1 = [&](double d) {
                return 20.0 * std::log10(40.0 * M_PI * d * fcG / 3.0) + std::min(0.03 * std::pow(h, 1.72), 10.0) * std::log10(d) -
                       std::min(0.044 * std::pow(h, 1.72), 14.77) + 0.002 * std::log10(h) * d;
            };
            const double dbp = 2.0 * M_PI * hb * hu * m_fc / 299792458.0;     // ~0.9 km at 806 MHz
            const double los = d2 <= dbp ? pl1(d3) : pl1(dbp) + 40.0 * std::log10(d3 / dbp);
            const double nlos = 161.04 - 7.1 * std::log10(W) + 7.5 * std::log10(h) - (24.37 - 3.7 * std::pow(h / hb, 2)) * std::log10(hb) +
                                (43.42 - 3.1 * std::log10(hb)) * (std::log10(d3) - 3.0) + 20.0 * std::log10(fcG) -
                                (3.2 * std::pow(std::log10(11.75 * hu), 2) - 4.97);
            pl = st.los ? los : std::max(los, nlos);
            sigma = st.los ? 4.0 : 8.0;
        }
        if (!st.init)
        {
            st.s = g_norm->GetValue();
            st.init = true;
            st.x = pu.x, st.y = pu.y, st.z = pu.z;
        }
        else
        {
            const double moved = std::sqrt((pu.x - st.x) * (pu.x - st.x) + (pu.y - st.y) * (pu.y - st.y) + (pu.z - st.z) * (pu.z - st.z));
            if (moved > 0.5)
            {
                const double rho = std::exp(-moved / O.dcor);
                st.s = rho * st.s + std::sqrt(1.0 - rho * rho) * g_norm->GetValue();
                st.x = pu.x, st.y = pu.y, st.z = pu.z;
            }
        }
        return pl + sigma * st.s + (ground ? 0.0 : m_excess);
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
    double m_fc = 806e6, m_excess = 0.0;
};
NS_OBJECT_ENSURE_REGISTERED(V7Loss);

// ------------------------------------------------------------------------------------------------ network
struct Net
{
    NodeContainer enbs, ues, bg, host;
    NetDeviceContainer enbDevs, ueDevs, bgDevs;
    std::vector<Ipv4Address> ueAddr, bgAddr;
    Ipv4Address hostAddr;
    Ptr<LteHelper> lte;
    Ptr<PointToPointEpcHelper> epc;
    NodeContainer interferers;
    std::vector<Ptr<WaveformGenerator>> gens;
};
Net g_net;

// per-drone radio bookkeeping
std::map<std::pair<uint16_t, uint16_t>, uint32_t> g_rntiUe;
std::vector<uint16_t> g_cell;
std::vector<double> g_ulSinrSum, g_dlSinrSum;
std::vector<uint32_t> g_ulSinrN, g_dlSinrN, g_handovers, g_rlf, g_hoFail;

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
void OnHoFail(uint32_t ue, uint64_t, uint16_t, uint16_t)
{
    g_hoFail[ue]++;
}
void OnUlSinr(uint16_t cellId, uint16_t rnti, double lin, uint8_t)
{
    auto it = g_rntiUe.find({cellId, rnti});
    if (it == g_rntiUe.end() || lin <= 0)
        return;
    g_ulSinrSum[it->second] += 10.0 * std::log10(lin);
    g_ulSinrN[it->second]++;
}
void OnDlSinr(uint32_t ue, uint16_t, uint16_t, double, double lin, uint8_t)
{
    if (lin <= 0)
        return;
    g_dlSinrSum[ue] += 10.0 * std::log10(lin);
    g_dlSinrN[ue]++;
}

void Build(bool trace)
{
    Net& n = g_net;
    Config::SetDefault("ns3::LteEnbPhy::TxPower", DoubleValue(46.0));
    Config::SetDefault("ns3::LteUePhy::TxPower", DoubleValue(23.0));
    Config::SetDefault("ns3::LteEnbPhy::NoiseFigure", DoubleValue(5.0));
    Config::SetDefault("ns3::LteUePhy::NoiseFigure", DoubleValue(9.0));
    Config::SetDefault("ns3::LteUePhy::EnableUplinkPowerControl", BooleanValue(true));
    Config::SetDefault("ns3::LteUePowerControl::ClosedLoop", BooleanValue(true));
    Config::SetDefault("ns3::LteUePowerControl::PoNominalPusch", IntegerValue(static_cast<int16_t>(O.p0)));
    Config::SetDefault("ns3::LteUePowerControl::Alpha", DoubleValue(O.alpha));
    Config::SetDefault("ns3::LteUePowerControl::Pcmax", DoubleValue(23.0));
    Config::SetDefault("ns3::LteUePhy::EnableRlfDetection", BooleanValue(true));
    Config::SetDefault("ns3::LteRlcUm::MaxTxBufferSize", UintegerValue(O.rlcKb * 1024));
    Config::SetDefault("ns3::LteRlcUm::DiscardTimerMs", UintegerValue(O.discardMs));
    Config::SetDefault("ns3::LteEnbRrc::EpsBearerToRlcMapping", EnumValue(LteEnbRrc::RLC_UM_ALWAYS));
    Config::SetDefault("ns3::LteHelper::UseIdealRrc", BooleanValue(O.idealRrc));
    Config::SetDefault("ns3::LteSpectrumPhy::CtrlErrorModelEnabled", BooleanValue(O.ctrlError));

    n.epc = CreateObject<PointToPointEpcHelper>();
    n.lte = CreateObject<LteHelper>();
    n.lte->SetEpcHelper(n.epc);
    n.lte->SetSchedulerType("ns3::PfFfMacScheduler");
    n.lte->SetPathlossModelType(V7Loss::GetTypeId());
    n.lte->SetPathlossModelAttribute("ExcessLoss", DoubleValue(O.excessDb));
    n.lte->SetEnbDeviceAttribute("DlBandwidth", UintegerValue(50));
    n.lte->SetEnbDeviceAttribute("UlBandwidth", UintegerValue(50));
    n.lte->SetEnbDeviceAttribute("DlEarfcn", UintegerValue(6300));
    n.lte->SetEnbDeviceAttribute("UlEarfcn", UintegerValue(24300));
    n.lte->SetHandoverAlgorithmType("ns3::A3RsrpHandoverAlgorithm");
    n.lte->SetHandoverAlgorithmAttribute("Hysteresis", DoubleValue(O.hystDb));
    n.lte->SetHandoverAlgorithmAttribute("TimeToTrigger", TimeValue(MilliSeconds(static_cast<int64_t>(O.tttMs))));
    if (!O.fading.empty())
    {
        n.lte->SetFadingModel("ns3::TraceFadingLossModel");
        n.lte->SetFadingModelAttribute("TraceFilename", StringValue(O.fading));
        n.lte->SetFadingModelAttribute("TraceLength", TimeValue(Seconds(10.0)));
        n.lte->SetFadingModelAttribute("SamplesNum", UintegerValue(10000));
        n.lte->SetFadingModelAttribute("WindowSize", TimeValue(Seconds(0.5)));
        n.lte->SetFadingModelAttribute("RbNum", UintegerValue(100));
    }

    g_sites.clear();
    if (O.sites == 2)
        g_sites = {{1250.0, 2500.0}, {3750.0, 2500.0}};
    else
        for (double y : {2500.0, -2500.0, 7500.0})
            for (double x : {1250.0, 3750.0, -1250.0, 6250.0})
                g_sites.push_back({x, y});
    const uint32_t nSites = g_sites.size();
    n.enbs.Create(nSites);
    n.ues.Create(O.nUes);
    const uint32_t bgSites = (O.neighbours == "waveform") ? std::min<uint32_t>(2, nSites) : nSites;     // sites 0 and 1 serve the square
    n.bg.Create(O.bgPerSite * bgSites);
    n.host.Create(1);
    for (uint32_t i = 0; i < nSites; ++i)
        g_enbNodeIds.insert(n.enbs.Get(i)->GetId());
    for (uint32_t i = 0; i < n.bg.GetN(); ++i)
        g_bgNodeIds.insert(n.bg.Get(i)->GetId());
    InternetStackHelper internet;
    internet.Install(n.ues);
    internet.Install(n.bg);
    internet.Install(n.host);

    PointToPointHelper p2p;
    p2p.SetDeviceAttribute("DataRate", DataRateValue(DataRate(static_cast<uint64_t>((O.paper2Bw > 0 ? O.paper2Bw : O.bwMbps) * 1e6))));
    p2p.SetChannelAttribute("Delay", TimeValue(MicroSeconds(static_cast<int64_t>(O.owdMs * 1000.0))));
    p2p.SetQueue("ns3::DropTailQueue", "MaxSize", QueueSizeValue(QueueSize("1000p")));
    NetDeviceContainer inet = p2p.Install(n.epc->GetPgwNode(), n.host.Get(0));
    if (O.paper2Loss > 0)
        for (uint32_t k = 0; k < 2; ++k)
        {
            Ptr<RateErrorModel> em = CreateObject<RateErrorModel>();
            em->SetAttribute("ErrorUnit", EnumValue(RateErrorModel::ERROR_UNIT_PACKET));
            em->SetAttribute("ErrorRate", DoubleValue(O.paper2Loss));
            inet.Get(k)->SetAttribute("ReceiveErrorModel", PointerValue(em));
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
    em.Install(n.bg);
    for (uint32_t i = 0; i < nSites; ++i)
        n.enbs.Get(i)->GetObject<MobilityModel>()->SetPosition(Vector(g_sites[i][0], g_sites[i][1], ENB_H));
    for (uint32_t i = 0; i < n.bg.GetN(); ++i)     // ground users spread over their site's area (2.5 km x 5 km), not under the mast
    {
        const auto& s = g_sites[i / O.bgPerSite];
        n.bg.Get(i)->GetObject<MobilityModel>()->SetPosition(
            Vector(s[0] + (g_uni->GetValue() - 0.5) * 2500.0, s[1] + (g_uni->GetValue() - 0.5) * 5000.0, BG_H));
    }
    MobilityHelper um;
    um.SetMobilityModel(trace ? "ns3::WaypointMobilityModel" : "ns3::ConstantVelocityMobilityModel");
    um.Install(n.ues);

    n.enbDevs = n.lte->InstallEnbDevice(n.enbs);
    n.ueDevs = n.lte->InstallUeDevice(n.ues);
    n.bgDevs = n.lte->InstallUeDevice(n.bg);
    for (auto [ch, fc] : {std::pair<Ptr<SpectrumChannel>, double>{n.lte->GetDownlinkSpectrumChannel(), 806e6},
                          std::pair<Ptr<SpectrumChannel>, double>{n.lte->GetUplinkSpectrumChannel(), 847e6}})
    {
        Ptr<V7Loss> m = DynamicCast<V7Loss>(ch->GetPropagationLossModel());
        NS_ABORT_MSG_IF(!m, "path loss model is not V7Loss");
        m->SetAttribute("Frequency", DoubleValue(fc));
    }
    n.lte->AddX2Interface(n.enbs);

    // Neighbour cells' load as interference (--neighbours waveform): their eNBs are real (DL control, handover targets), their users are
    // replaced by spectrum waveforms LENA hears as interference -- uplink: --nb-ul-users power-controlled ground transmitters per cell, each on
    // its share of the band, on --nb-ul-load of the time; downlink: the mast at 46 dBm on --nb-dl-load of the time. Real users there cost ~4x
    // the run time (each user is computed at every cell every millisecond) for the same interference.
    if (O.neighbours == "waveform" && nSites > 2)
    {
        Ptr<V7Loss> ulLoss = DynamicCast<V7Loss>(n.lte->GetUplinkSpectrumChannel()->GetPropagationLossModel());
        for (uint32_t s = 2; s < nSites; ++s)
        {
            for (uint32_t u = 0; u < O.nbUlUsers; ++u)
            {
                Ptr<Node> g = CreateObject<Node>();
                Ptr<ConstantPositionMobilityModel> mob = CreateObject<ConstantPositionMobilityModel>();
                mob->SetPosition(Vector(g_sites[s][0] + (g_uni->GetValue() - 0.5) * 2500.0, g_sites[s][1] + (g_uni->GetValue() - 0.5) * 5000.0, BG_H));
                g->AggregateObject(mob);
                const double pl = ulLoss->Loss(mob, n.enbs.Get(s)->GetObject<MobilityModel>());
                std::vector<int> rbs;
                for (int rb = 50 * u / O.nbUlUsers; rb < static_cast<int>(50 * (u + 1) / O.nbUlUsers); ++rb)
                    rbs.push_back(rb);
                const double p = std::min(23.0, O.p0 + 10.0 * std::log10(rbs.size()) + O.alpha * pl);     // the same fractional power control
                WaveformGeneratorHelper wh;
                wh.SetChannel(n.lte->GetUplinkSpectrumChannel());
                wh.SetTxPowerSpectralDensity(LteSpectrumValueHelper::CreateTxPowerSpectralDensity(24300, 50, p, rbs));
                const int ulPeriods[] = {7, 11, 13, 17, 19};
                wh.SetPhyAttribute("Period", TimeValue(MilliSeconds(ulPeriods[u % 5])));
                wh.SetPhyAttribute("DutyCycle", DoubleValue(O.nbUlLoad));
                NetDeviceContainer dev = wh.Install(g);
                n.interferers.Add(g);
                n.gens.push_back(DynamicCast<WaveformGenerator>(dev.Get(0)->GetObject<NonCommunicatingNetDevice>()->GetPhy()));
            }
            // downlink: the mast's data on --nb-dl-load of the time, as 5 groups of 10 RBs with their own periods (a scheduler loads random
            // RBs every TTI; one full-band on/off burst from every mast at once made the interference far burstier than a real network's)
            const int dlPeriods[] = {7, 9, 11, 13, 17};
            for (int grp = 0; grp < 5; ++grp)
            {
                Ptr<Node> g = CreateObject<Node>();
                Ptr<ConstantPositionMobilityModel> mob = CreateObject<ConstantPositionMobilityModel>();
                mob->SetPosition(Vector(g_sites[s][0], g_sites[s][1], ENB_H));
                g->AggregateObject(mob);
                g_enbNodeIds.insert(g->GetId());       // the path loss treats it as a mast
                std::vector<int> rbs;
                for (int rb = 10 * grp; rb < 10 * (grp + 1); ++rb)
                    rbs.push_back(rb);
                WaveformGeneratorHelper wh;
                wh.SetChannel(n.lte->GetDownlinkSpectrumChannel());
                wh.SetTxPowerSpectralDensity(LteSpectrumValueHelper::CreateTxPowerSpectralDensity(6300, 50, 46.0 - 10.0 * std::log10(5.0), rbs));
                wh.SetPhyAttribute("Period", TimeValue(MilliSeconds(dlPeriods[grp])));
                wh.SetPhyAttribute("DutyCycle", DoubleValue(O.nbDlLoad));
                NetDeviceContainer dev = wh.Install(g);
                n.interferers.Add(g);
                n.gens.push_back(DynamicCast<WaveformGenerator>(dev.Get(0)->GetObject<NonCommunicatingNetDevice>()->GetPhy()));
            }
        }
    }

    Ipv4InterfaceContainer ueIfs = n.epc->AssignUeIpv4Address(NetDeviceContainer(n.ueDevs));
    Ipv4InterfaceContainer bgIfs = n.epc->AssignUeIpv4Address(NetDeviceContainer(n.bgDevs));
    for (uint32_t i = 0; i < O.nUes; ++i)
    {
        n.ueAddr.push_back(ueIfs.GetAddress(i));
        routing.GetStaticRouting(n.ues.Get(i)->GetObject<Ipv4>())->SetDefaultRoute(n.epc->GetUeDefaultGatewayAddress(), 1);
    }
    for (uint32_t i = 0; i < n.bg.GetN(); ++i)
    {
        n.bgAddr.push_back(bgIfs.GetAddress(i));
        routing.GetStaticRouting(n.bg.Get(i)->GetObject<Ipv4>())->SetDefaultRoute(n.epc->GetUeDefaultGatewayAddress(), 1);
    }
    // ONE bearer per drone (the default, QCI 9): a commercial SIM gets no operator-provisioned priority bearer for MAVLink, so telemetry and
    // commands share the modem's queue with the camera frames. (A dedicated QCI 7 bearer was tried: in this LENA build it did not change uplink
    // routing at all -- bit-identical runs -- and it is not what the kit's SIM would get.) Priority is the relay's job: see pacing.
    const uint32_t N = O.nUes;
    g_cell.assign(N, 0);
    g_ulSinrSum.assign(N, 0);
    g_dlSinrSum.assign(N, 0);
    g_ulSinrN.assign(N, 0);
    g_dlSinrN.assign(N, 0);
    g_handovers.assign(N, 0);
    g_rlf.assign(N, 0);
    g_hoFail.assign(N, 0);
}

std::map<std::pair<uint32_t, uint32_t>, uint64_t> g_lcBytes;     // (drone, LCID) -> UL bytes at RLC (diagnostic)
void OnUeRlcTx(uint32_t ue, uint32_t drbLcid, uint16_t, uint8_t, uint32_t bytes)
{
    g_lcBytes[{ue, drbLcid}] += bytes;      // keyed by the bearer's own LCID (the RLC's trace argument is not reliable for this)
}
void HookRlc()
{
    for (uint32_t i = 0; i < g_net.ueDevs.GetN(); ++i)
    {
        Ptr<LteUeRrc> rrc = g_net.ueDevs.Get(i)->GetObject<LteUeNetDevice>()->GetRrc();
        PointerValue v;
        ObjectMapValue drbs;
        rrc->GetAttribute("DataRadioBearerMap", drbs);
        for (auto it = drbs.Begin(); it != drbs.End(); ++it)
        {
            Ptr<LteDataRadioBearerInfo> drb = DynamicCast<LteDataRadioBearerInfo>(it->second);
            if (drb && drb->m_rlc)
                drb->m_rlc->TraceConnectWithoutContext("TxPDU", MakeBoundCallback(&OnUeRlcTx, i, static_cast<uint32_t>(drb->m_logicalChannelIdentity)));
            if (drb && std::getenv("V7_DEBUG"))
                std::cerr << "ue " << i << " drb lcid " << int(drb->m_logicalChannelIdentity) << " eps bearer " << int(drb->m_epsBearerIdentity)
                          << " drbid " << int(drb->m_drbIdentity) << "\n";
        }
    }
}
void Attach()
{
    Net& n = g_net;
    n.lte->AttachToClosestEnb(n.ueDevs, n.enbDevs);
    n.lte->AttachToClosestEnb(n.bgDevs, n.enbDevs);
    for (uint32_t i = 0; i < n.ueDevs.GetN(); ++i)
    {
        Ptr<LteUeNetDevice> d = n.ueDevs.Get(i)->GetObject<LteUeNetDevice>();
        d->GetRrc()->TraceConnectWithoutContext("ConnectionEstablished", MakeBoundCallback(&OnConn, i));
        d->GetRrc()->TraceConnectWithoutContext("HandoverEndOk", MakeBoundCallback(&OnHoEnd, i));
        d->GetRrc()->TraceConnectWithoutContext("HandoverEndError", MakeBoundCallback(&OnHoFail, i));
        d->GetRrc()->TraceConnectWithoutContext("RadioLinkFailure", MakeBoundCallback(&OnRlf, i));
        d->GetPhy()->TraceConnectWithoutContext("ReportCurrentCellRsrpSinr", MakeBoundCallback(&OnDlSinr, i));
    }
    for (uint32_t e = 0; e < n.enbDevs.GetN(); ++e)
        n.enbDevs.Get(e)->GetObject<LteEnbNetDevice>()->GetPhy()->TraceConnectWithoutContext("ReportUeSinr", MakeCallback(&OnUlSinr));
}

// ------------------------------------------------------------------------------------------------ packets
enum Kind : uint8_t
{
    K_CHUNK = 1,
    K_TELEM = 2,
    K_MIS = 3,        // ground -> drone: MISSION_COUNT / MISSION_ITEM_INT / COMMAND_LONG(MISSION_START)
    K_MISR = 4,       // drone -> ground: MISSION_REQUEST_INT / MISSION_ACK / COMMAND_ACK
    K_HB = 5,
    K_REPORT = 6,
    K_NACK = 7,
    K_FB = 8,
    K_BG = 9
};
struct Hdr      // the first bytes of every application payload
{
    uint8_t kind = 0, sub = 0;
    uint16_t a = 0, b = 0, c = 0;      // chunk: packet index, block index, (unused); telem: type; cmd: attempt
    uint32_t id = 0;                   // frame id / message seq / command id
    double t = 0;                      // capture or send time (s)
};
Ptr<Packet> Make(const Hdr& h, uint32_t appBytes, const std::vector<uint16_t>* extra = nullptr)
{
    const uint32_t size = std::max<uint32_t>(appBytes, sizeof(Hdr) + (extra ? 2 * extra->size() : 0)) + TUN;
    std::vector<uint8_t> buf(size, 0);
    std::memcpy(buf.data(), &h, sizeof(Hdr));
    if (extra && !extra->empty())
        std::memcpy(buf.data() + sizeof(Hdr), extra->data(), 2 * extra->size());
    return Create<Packet>(buf.data(), size);
}
Hdr Read(Ptr<Packet> p, std::vector<uint16_t>* extra = nullptr)
{
    std::vector<uint8_t> buf(p->GetSize());
    p->CopyData(buf.data(), buf.size());
    Hdr h;
    std::memcpy(&h, buf.data(), sizeof(Hdr));
    if (extra && h.kind == K_NACK)
    {
        extra->resize(h.c);
        std::memcpy(extra->data(), buf.data() + sizeof(Hdr), 2 * h.c);
    }
    return h;
}

// ------------------------------------------------------------------------------------------------ the drones' traffic
struct Block
{
    uint16_t k = 0, m = 0, first = 0;      // data packets, parity packets, index of its first packet
    std::set<uint16_t> got;
};
struct TxFrame      // relay side
{
    uint32_t id = 0;
    double t = 0;
    uint32_t bytes = 0;
    std::vector<Block> blocks;
    uint16_t total = 0;
    bool open = false;
    double pace = 0;      // the pacing rate this frame left at (b/s)
};
struct RxFrame      // controller side
{
    uint32_t id = 0;
    double t = 0, firstRx = -1, lastRx = -1, gapMean = 0.02, done = -1;
    uint32_t bytes = 0, nRx = 0, rounds = 0, sentFirst = 0, maxIdx = 0, firstMax = 0;
    uint16_t total = 0;
    std::vector<Block> blocks;
    bool closed = false;
    EventId gapTimer;
};
struct FrameRec      // what the bank keeps: one row per captured frame
{
    uint32_t id;
    double t, done;
    uint32_t bytes, pkts;
    int status;      // 1 decoded, 0 lost (timeout), -1 skipped (one in flight)
};

struct Drone
{
    uint32_t i = 0;
    Ptr<Socket> frameTx, c2Ue, frameRx, c2Host;
    // relay
    TxFrame cur;
    std::map<uint32_t, TxFrame> cache;     // the last frames, for repair
    uint32_t nextFrame = 0;
    double lossEwma = 0.0;
    uint32_t pktsUp = 0;
    uint64_t bytesRx = 0;      // frame packets that reached the controller (incl. parity and repairs)
    // pacing: frame chunks leave the relay at paceBps (repairs first); MAVLink is never queued here
    std::deque<std::pair<uint32_t, uint16_t>> txq;      // (frame id, packet index)
    std::deque<std::pair<uint32_t, uint16_t>> rtxq;     // repairs
    bool pumping = false;
    double paceBps = 2e6, goodputBps = -1, srttFrame = -1;      // smoothed frame transfer time (capture -> report)
    uint64_t sentWin = 0;              // relay: bytes paced out since the last feedback
    double lastFb = -1;                // relay: when the last feedback arrived
    double minOwd = -1, fbQ = 0;       // controller: one-way delay floor, the window's largest queueing delay
    double fbFirst = -1, fbLast = -1;  // controller: the window's first and last arrival (its ACTIVE span: frames come in bursts)
    uint64_t fbBytes = 0;
    uint32_t fbPkts = 0;
    bool fbAny = false;
    bool airborne = true;
    // controller
    std::map<uint32_t, RxFrame> rx;
    std::set<uint32_t> reported;
    std::vector<FrameRec> recs;
    double lastPosGen = -1, lastPosRx = -1;      // newest delivered GLOBAL_POSITION_INT: its generation time
    double lastHbRx = -1;                        // newest GCS heartbeat delivered at the drone (its send time)
    std::vector<std::array<double, 2>> telemDelay;     // trace: (send t, delay or -1) of each GLOBAL_POSITION_INT
    std::vector<std::array<double, 2>> hbDelay;        // trace: GCS heartbeat (send t, delay or -1)
    uint32_t telemSeq = 0, hbSeq = 0;
    std::vector<std::array<double, 3>> resolved;     // daemon: uploads resolved this second (id, completion time or -1, retransmissions)
    std::vector<FrameRec> newFrames;
};
std::vector<Drone> g_d;

struct Upload
{
    uint32_t ue = 0, k = 10;
    double t0 = 0, done = -1;
    uint32_t ex = 0, tries = 0, rtx = 0;
    bool arq = true, over = false;
    EventId timer;
};
std::vector<Upload> g_up;
constexpr uint32_t MIS_COUNT_B = 20, MIS_ITEM_B = 51, MIS_START_B = 45, MIS_REQ_B = 17, MIS_ACK_B = 16, CMD_ACK_B = 22;
void OnUploadReply(uint32_t id, uint32_t ex);

uint32_t PacketsFor(uint32_t bytes)
{
    return std::max<uint32_t>(1, static_cast<uint32_t>(std::ceil(bytes / O.chunkB)));
}
bool UsesFec()
{
    return O.transport == "fec" || O.transport == "fecrepair" || O.transport == "adaptive";
}
bool UsesRepair()
{
    return O.transport == "repair" || O.transport == "fecrepair" || O.transport == "adaptive";
}
double FecRatio(const Drone& d)
{
    if (O.transport == "adaptive")
        return std::clamp(2.0 * d.lossEwma + 0.05, 0.10, 0.50);
    return O.fecRatio;
}

void SendChunk(Drone& d, const TxFrame& f, uint16_t idx, bool repair)
{
    Hdr h;
    h.kind = K_CHUNK;
    h.sub = repair ? 1 : 0;
    h.a = idx;
    h.b = static_cast<uint16_t>(f.total);
    h.id = f.id;
    h.t = Simulator::Now().GetSeconds();      // send time: the receiver's one-way delay (the controller's queueing signal)
    // every chunk carries the frame's capture time and layout (bytes, blocks, data/parity per block): any first packet sets up the frame
    uint16_t cap[4];
    std::memcpy(cap, &f.t, sizeof(double));
    std::vector<uint16_t> extra = {cap[0], cap[1], cap[2], cap[3], static_cast<uint16_t>(f.bytes & 0xffff), static_cast<uint16_t>(f.bytes >> 16),
                                   static_cast<uint16_t>(f.blocks.size())};
    for (const auto& b : f.blocks)
    {
        extra.push_back(b.k);
        extra.push_back(b.m);
    }
    h.c = static_cast<uint16_t>(extra.size());
    const uint32_t app = static_cast<uint32_t>(CHUNK_HDR + O.chunkB);
    const uint32_t size = app + TUN;
    std::vector<uint8_t> buf(size, 0);
    std::memcpy(buf.data(), &h, sizeof(Hdr));
    std::memcpy(buf.data() + sizeof(Hdr), extra.data(), 2 * extra.size());
    d.frameTx->SendTo(Create<Packet>(buf.data(), size), 0, InetSocketAddress(g_net.hostAddr, P_FRAME + d.i));
    d.pktsUp++;
    d.sentWin += size + 28;
}

void CheckLost(uint32_t i, uint32_t id, double t, uint32_t bytes, uint32_t pkts);
void Pump(uint32_t i)      // send the next queued chunk and schedule the one after at the pacing rate
{
    Drone& d = g_d[i];
    if (d.pumping)
        return;
    std::pair<uint32_t, uint16_t> next;
    bool repair = false;
    if (!d.rtxq.empty())
        next = d.rtxq.front(), d.rtxq.pop_front(), repair = true;
    else if (!d.txq.empty())
        next = d.txq.front(), d.txq.pop_front();
    else
        return;
    auto it = d.cache.find(next.first);
    if (it != d.cache.end())
        SendChunk(d, it->second, next.second, repair);
    d.pumping = true;
    const double gap = (CHUNK_HDR + O.chunkB + TUN + 28) * 8.0 / d.paceBps;
    Simulator::Schedule(Seconds(gap), [i]() {
        g_d[i].pumping = false;
        Pump(i);
    });
}
void Capture(uint32_t i)
{
    Drone& d = g_d[i];
    const double now = Simulator::Now().GetSeconds();
    Simulator::Schedule(Seconds(1.0 / O.fps), &Capture, i);
    if (!d.airborne)
        return;
    const uint32_t id = d.nextFrame++;
    Ptr<NormalRandomVariable> nz = g_norm;
    const uint32_t bytes = static_cast<uint32_t>(std::clamp(std::exp(O.frameMu + O.frameSigma * nz->GetValue()), 20000.0, 600000.0));
    // one frame in flight; a report lost in a handover must not stall the relay for the whole frame timeout
    const double inflight = d.srttFrame < 0 ? O.frameTimeout : std::clamp(2.0 * d.srttFrame + 0.2, 0.3, O.frameTimeout);
    if (d.cur.open && now - d.cur.t < inflight)
    {
        d.recs.push_back({id, now, -1.0, bytes, 0, -1});     // skipped: the last frame has no report yet
        d.newFrames.push_back(d.recs.back());
        return;
    }
    TxFrame f;
    f.id = id;
    f.t = now;
    f.bytes = bytes;
    const uint32_t k = PacketsFor(bytes);
    const double r = UsesFec() ? FecRatio(d) : 0.0;
    uint16_t idx = 0;
    for (uint32_t s = 0; s < k; s += BLOCK)
    {
        Block b;
        b.k = static_cast<uint16_t>(std::min<uint32_t>(BLOCK, k - s));
        b.m = static_cast<uint16_t>(r > 0 ? std::ceil(r * b.k) : 0);
        b.first = idx;
        idx += b.k + b.m;
        f.blocks.push_back(b);
    }
    f.total = idx;
    f.open = true;
    f.pace = d.paceBps;
    d.cur = f;
    d.cache[id] = f;
    while (d.cache.size() > 4)
        d.cache.erase(d.cache.begin());
    if (!O.pacing)
    {
        // a naive relay writes the whole frame to the modem at once (USB/RNDIS: no back-pressure from the radio); the RLC buffer absorbs or
        // drops it, and the MAVLink behind it waits
        for (uint16_t p = 0; p < f.total; ++p)
            SendChunk(d, f, p, false);
    }
    else
    {
        d.txq.clear();      // a newer frame replaces whatever is left of an older one (one frame in flight)
        for (uint16_t p = 0; p < f.total; ++p)
            d.txq.push_back({id, p});
        Pump(i);
    }
    Simulator::Schedule(Seconds(O.frameTimeout + 0.05), &CheckLost, i, id, now, bytes, static_cast<uint32_t>(f.total));
}

void CheckLost(uint32_t i, uint32_t id, double t, uint32_t bytes, uint32_t pkts)
{
    Drone& d = g_d[i];
    if (d.reported.count(id))
        return;
    d.reported.insert(id);
    FrameRec r{id, t, -1.0, bytes, pkts, 0};      // not one chunk arrived: the controller never saw this frame
    d.recs.push_back(r);
    d.newFrames.push_back(r);
}

// controller: frame bookkeeping
void Report(Drone& d, RxFrame& f, bool ok)
{
    if (f.closed)
        return;
    f.closed = true;
    if (f.rounds == 0)
        f.sentFirst = f.nRx, f.firstMax = f.maxIdx;
    Simulator::Cancel(f.gapTimer);
    const double now = Simulator::Now().GetSeconds();
    f.done = ok ? now : -1.0;
    FrameRec r{f.id, f.t, f.done, f.bytes, f.total, ok ? 1 : 0};
    d.recs.push_back(r);
    d.newFrames.push_back(r);
    d.reported.insert(f.id);
    Hdr h;
    h.kind = K_REPORT;
    h.id = f.id;
    // the chunk loss the adaptive FEC steers by: first-pass packets received among those sent before the last one that arrived (the relay sends
    // in index order), so parity a decoded frame did not need is not counted as lost (it was, before 2026-11-26, and drove the parity to 50 % on a
    // clean link); a frame given up counts against all its packets
    h.a = static_cast<uint16_t>(std::min<uint32_t>(f.sentFirst, 65535));
    h.b = static_cast<uint16_t>(ok ? std::min<uint32_t>(f.firstMax + 1, f.total) : f.total);
    h.sub = ok ? 1 : 0;
    h.c = static_cast<uint16_t>(std::min<uint32_t>(f.nRx, 65535));
    h.t = (f.firstRx >= 0 && f.lastRx > f.firstRx) ? f.lastRx - f.firstRx : 0.0;     // how long this frame's packets took to arrive
    d.c2Host->SendTo(Make(h, 20), 0, InetSocketAddress(g_net.ueAddr[d.i], P_UE_C2));
}
bool Decodable(const RxFrame& f)
{
    for (const auto& b : f.blocks)
        if (b.got.size() < b.k)
            return false;
    return true;
}
void OnGap(uint32_t i, uint32_t id);
void ArmGap(Drone& d, RxFrame& f)
{
    Simulator::Cancel(f.gapTimer);
    const double tau = std::max(0.03, 4.0 * f.gapMean);
    f.gapTimer = Simulator::Schedule(Seconds(tau), &OnGap, d.i, f.id);
}
void OnGap(uint32_t i, uint32_t id)
{
    Drone& d = g_d[i];
    auto it = d.rx.find(id);
    if (it == d.rx.end() || it->second.closed)
        return;
    RxFrame& f = it->second;
    const double now = Simulator::Now().GetSeconds();
    if (f.rounds == 0)
        f.sentFirst = f.nRx, f.firstMax = f.maxIdx;
    if (UsesRepair() && f.rounds < O.repairRounds && now - f.t < O.frameTimeout)
    {
        std::vector<uint16_t> miss;
        for (const auto& b : f.blocks)
            if (b.got.size() < b.k)
                for (uint16_t p = b.first; p < b.first + b.k + b.m; ++p)
                    if (!b.got.count(p))
                        miss.push_back(p);
        f.rounds++;
        for (size_t s = 0; s < miss.size(); s += 600)     // one NACK per <= 600 indices (MTU)
        {
            std::vector<uint16_t> part(miss.begin() + s, miss.begin() + std::min(miss.size(), s + 600));
            Hdr h;
            h.kind = K_NACK;
            h.id = id;
            h.c = static_cast<uint16_t>(part.size());
            d.c2Host->SendTo(Make(h, 16 + 2 * part.size(), &part), 0, InetSocketAddress(g_net.ueAddr[i], P_UE_C2));
        }
        // the repairs need a round trip: wait the RTO-like budget before the next round
        Simulator::Cancel(f.gapTimer);
        f.gapTimer = Simulator::Schedule(Seconds(std::max(0.3, 8.0 * f.gapMean)), &OnGap, i, id);
    }
}
void FrameTimeout(uint32_t i, uint32_t id)
{
    Drone& d = g_d[i];
    auto it = d.rx.find(id);
    if (it != d.rx.end() && !it->second.closed)
        Report(d, it->second, false);
}
void RecvFrame(uint32_t i, Ptr<Socket> s)
{
    Drone& d = g_d[i];
    Address from;
    while (Ptr<Packet> p = s->RecvFrom(from))
    {
        std::vector<uint8_t> buf(p->GetSize());
        p->CopyData(buf.data(), buf.size());
        Hdr h;
        std::memcpy(&h, buf.data(), sizeof(Hdr));
        if (h.kind != K_CHUNK)
            continue;
        const double now = Simulator::Now().GetSeconds();
        auto it = d.rx.find(h.id);
        if (it == d.rx.end())
        {
            std::vector<uint16_t> extra(h.c);
            std::memcpy(extra.data(), buf.data() + sizeof(Hdr), 2 * h.c);
            double capT;
            std::memcpy(&capT, extra.data(), sizeof(double));
            if (now - capT > O.frameTimeout)
                continue;      // a chunk of a frame already given up and forgotten
            RxFrame f;
            f.id = h.id;
            f.t = capT;
            f.total = h.b;
            f.bytes = extra[4] | (static_cast<uint32_t>(extra[5]) << 16);
            uint16_t first = 0;
            for (uint16_t b = 0; b < extra[6]; ++b)
            {
                Block bl;
                bl.k = extra[7 + 2 * b];
                bl.m = extra[8 + 2 * b];
                bl.first = first;
                first += bl.k + bl.m;
                f.blocks.push_back(bl);
            }
            it = d.rx.emplace(h.id, f).first;
            Simulator::Schedule(Seconds(std::max(0.0, capT + O.frameTimeout - now)), &FrameTimeout, i, h.id);
            while (d.rx.size() > 16)
                d.rx.erase(d.rx.begin());
        }
        RxFrame& f = it->second;
        d.bytesRx += p->GetSize() + 28;
        // congestion feedback: bytes and queueing delay (one-way delay above its running minimum) in this 250 ms window
        const double owd = now - h.t;
        d.minOwd = d.minOwd < 0 ? owd : std::min(d.minOwd, owd);
        d.fbBytes += p->GetSize() + 28;
        d.fbPkts++;
        d.fbQ = std::max(d.fbQ, owd - d.minOwd);
        if (d.fbFirst < 0)
            d.fbFirst = now;
        d.fbLast = now;
        d.fbAny = true;
        if (f.closed)
            continue;
        if (f.lastRx >= 0)
            f.gapMean = 0.8 * f.gapMean + 0.2 * std::min(now - f.lastRx, 0.5);
        else
            f.firstRx = now;
        f.lastRx = now;
        f.nRx++;
        if (h.sub == 0)
            f.maxIdx = std::max<uint32_t>(f.maxIdx, h.a);
        for (auto& b : f.blocks)
            if (h.a >= b.first && h.a < b.first + b.k + b.m)
                b.got.insert(h.a);
        if (Decodable(f))
        {
            if (f.rounds == 0)
                f.sentFirst = f.nRx, f.firstMax = f.maxIdx;
            Report(d, f, true);
        }
        else
            ArmGap(d, f);
    }
}

// relay: C2 receive (commands, heartbeat, reports, NACKs)
void SendTelem(uint32_t i, uint8_t type, uint32_t bytes, double period);
void RecvUeC2(uint32_t i, Ptr<Socket> s)
{
    Drone& d = g_d[i];
    Address from;
    const double now = Simulator::Now().GetSeconds();
    while (Ptr<Packet> p = s->RecvFrom(from))
    {
        std::vector<uint16_t> extra;
        Hdr h = Read(p, &extra);
        if (h.kind == K_MIS)
        {
            // PX4 answers every copy it receives (a resent item is answered again)
            Hdr a;
            a.kind = K_MISR;
            a.id = h.id;
            a.a = h.a;
            a.t = h.t;
            const uint32_t k = h.id < g_up.size() ? g_up[h.id].k : O.missionItems;
            const uint32_t bytes = h.a < k ? MIS_REQ_B : (h.a == k ? MIS_ACK_B : CMD_ACK_B);
            d.c2Ue->SendTo(Make(a, bytes), 0, InetSocketAddress(g_net.hostAddr, P_C2 + i));
        }
        else if (h.kind == K_HB)
        {
            d.lastHbRx = std::max(d.lastHbRx, h.t);
            if (h.id < d.hbDelay.size())
                d.hbDelay[h.id][1] = now - h.t;
        }
        else if (h.kind == K_REPORT)
        {
            const double loss = h.b > 0 ? 1.0 - std::min(1.0, h.a / static_cast<double>(h.b)) : 0.0;
            d.lossEwma = 0.7 * d.lossEwma + 0.3 * loss;
            if (d.cur.open && d.cur.id == h.id)
                d.cur.open = false;
            if (h.sub)       // decoded: the rest of its parity (and any repair queued for it) is not sent
            {
                const uint32_t fid = h.id;
                auto same = [fid](const std::pair<uint32_t, uint16_t>& e) { return e.first == fid; };
                d.txq.erase(std::remove_if(d.txq.begin(), d.txq.end(), same), d.txq.end());
                d.rtxq.erase(std::remove_if(d.rtxq.begin(), d.rtxq.end(), same), d.rtxq.end());
            }
            auto cf = d.cache.find(h.id);
            const double transfer = cf != d.cache.end() ? now - cf->second.t : 0.0;
            if (h.sub)
                d.srttFrame = d.srttFrame < 0 ? transfer : 0.875 * d.srttFrame + 0.125 * transfer;
            if (h.t > 0.05 && h.c > 4)
                d.goodputBps = h.c * (CHUNK_HDR + O.chunkB + TUN + 28) * 8.0 / h.t;
        }
        else if (h.kind == K_FB)
        {
            // a delay-based rate controller (the scheme of GCC / NADA for real-time video, simplified). The received rate is measured over the
            // window's ACTIVE span (first to last arrival): frames come in bursts, and a rate over the whole 250 ms (idle gaps included)
            // understated the link and held the pace near 2 Mb/s, so a 180 kB frame took ~1 s and every other frame was skipped (before
            // 2026-11-26). Queue under 50 ms while the relay had data: +8 %; over 150 ms: 0.85 x the active received rate; nothing arrived
            // while it sent: x 0.7. 64 kb/s .. 20 Mb/s.
            d.lastFb = now;
            const double span = h.b / 1e4, q = h.a / 1000.0;
            const double recv = (h.c >= 4 && span > 0.02) ? h.id * 8.0 / span : -1.0;
            if (!h.sub)
            {
                if (d.sentWin > 0)
                    d.paceBps = std::max(6.4e4, d.paceBps * 0.7);
            }
            else if (q > 0.15)
                d.paceBps = std::max(6.4e4, 0.85 * (recv > 0 ? std::min(recv, d.paceBps) : d.paceBps));
            else if (q < 0.05 && d.sentWin > 0)
                d.paceBps = std::min(2e7, d.paceBps * 1.08);
            d.sentWin = 0;
        }
        else if (h.kind == K_NACK)
        {
            auto it = d.cache.find(h.id);
            if (it == d.cache.end())
                continue;
            for (uint16_t idx : extra)
                if (idx < it->second.total)
                {
                    if (O.pacing)
                        d.rtxq.push_back({h.id, idx});
                    else
                        SendChunk(d, it->second, idx, true);
                }
            if (O.pacing)
                Pump(i);
        }
    }
}
// controller: C2 receive (telemetry, ACKs)
void RecvHostC2(uint32_t i, Ptr<Socket> s)
{
    Drone& d = g_d[i];
    Address from;
    const double now = Simulator::Now().GetSeconds();
    while (Ptr<Packet> p = s->RecvFrom(from))
    {
        Hdr h = Read(p);
        if (h.kind == K_TELEM && h.sub == 1)      // GLOBAL_POSITION_INT
        {
            if (h.t > d.lastPosGen)
            {
                d.lastPosGen = h.t;
                d.lastPosRx = now;
            }
            if (h.id < d.telemDelay.size())
                d.telemDelay[h.id][1] = now - h.t;
        }
        else if (h.kind == K_MISR)
            OnUploadReply(h.id, h.a);
    }
}

void SendTelem(uint32_t i, uint8_t type, uint32_t bytes, double period)
{
    Drone& d = g_d[i];
    const double now = Simulator::Now().GetSeconds();
    Hdr h;
    h.kind = K_TELEM;
    h.sub = type;
    h.t = now;
    if (type == 1)
    {
        h.id = d.telemSeq++;
        d.telemDelay.push_back({now, -1.0});
    }
    d.c2Ue->SendTo(Make(h, bytes), 0, InetSocketAddress(g_net.hostAddr, P_C2 + i));
    Simulator::Schedule(Seconds(period), &SendTelem, i, type, bytes, period);
}
void SendHb(uint32_t i)
{
    Drone& d = g_d[i];
    const double now = Simulator::Now().GetSeconds();
    Hdr h;
    h.kind = K_HB;
    h.id = d.hbSeq++;
    h.t = now;
    d.hbDelay.push_back({now, -1.0});
    d.c2Host->SendTo(Make(h, 21), 0, InetSocketAddress(g_net.ueAddr[i], P_UE_C2));
    Simulator::Schedule(Seconds(1.0), &SendHb, i);
}
// MAVLink mission upload (https://mavlink.io/en/services/mission.html), ground -> drone, then MISSION_START: k + 2 exchanges, each a ground message
// answered by the drone -- MISSION_COUNT -> MISSION_REQUEST_INT(0); MISSION_ITEM_INT(j) -> MISSION_REQUEST_INT(j + 1) (the last item -> MISSION_ACK);
// COMMAND_LONG(MAV_CMD_MISSION_START) -> COMMAND_ACK. With retries (paper 1's "action" arm) the ground resends a message whose answer has not come
// back in --mission-retry-s (QGroundControl: 250 ms) at most --mission-retries (5) times; without, it sends each once and waits --mission-wait-s
// (the same 1.5 s budget) for the answer. An exchange that runs out fails the upload. MAVLink 2 sizes (10 B header + payload + 2 B CRC).

void UploadTimer(uint32_t id);
void UploadSend(uint32_t id)
{
    Upload& u = g_up[id];
    Drone& d = g_d[u.ue];
    Hdr h;
    h.kind = K_MIS;
    h.id = id;
    h.a = static_cast<uint16_t>(u.ex);
    h.t = Simulator::Now().GetSeconds();
    const uint32_t bytes = u.ex == 0 ? MIS_COUNT_B : (u.ex <= u.k ? MIS_ITEM_B : MIS_START_B);
    d.c2Host->SendTo(Make(h, bytes), 0, InetSocketAddress(g_net.ueAddr[u.ue], P_UE_C2));
    Simulator::Cancel(u.timer);
    u.timer = Simulator::Schedule(Seconds(u.arq ? O.missionRetryS : O.missionWaitS), &UploadTimer, id);
}
void UploadEnd(uint32_t id, bool ok)
{
    Upload& u = g_up[id];
    if (u.over)
        return;
    u.over = true;
    Simulator::Cancel(u.timer);
    u.done = ok ? Simulator::Now().GetSeconds() : -1.0;
    g_d[u.ue].resolved.push_back({static_cast<double>(id), u.done, static_cast<double>(u.rtx)});
}
void UploadTimer(uint32_t id)
{
    Upload& u = g_up[id];
    if (u.over)
        return;
    if (u.arq && u.tries < O.missionRetries)
    {
        u.tries++;
        u.rtx++;
        UploadSend(id);
    }
    else
        UploadEnd(id, false);
}
uint32_t NewUpload(uint32_t i, bool arq)
{
    Upload u;
    u.ue = i;
    u.k = O.missionItems;
    u.t0 = Simulator::Now().GetSeconds();
    u.arq = arq;
    g_up.push_back(u);
    const uint32_t id = g_up.size() - 1;
    UploadSend(id);
    return id;
}
void OnUploadReply(uint32_t id, uint32_t ex)      // the ground got the drone's answer to exchange ex
{
    if (id >= g_up.size())
        return;
    Upload& u = g_up[id];
    if (u.over || ex != u.ex)
        return;      // a duplicate answer to an exchange already done
    u.ex++;
    u.tries = 0;
    if (u.ex > u.k + 1)
        UploadEnd(id, true);
    else
        UploadSend(id);
}
// trace mode: every second each drone starts TWO uploads, one with the protocol's retries and one without, so the bank can replay either arm's
// upload starting in any second (the real controller uploads one sweep every ~80-110 s; probing every second adds ~20 kb/s each way per drone)
std::vector<std::vector<std::array<int64_t, 2>>> g_probeUp;      // per drone, per probe second: (upload id with retries, without)
void ProbeMission(uint32_t i)
{
    g_probeUp[i].push_back({static_cast<int64_t>(NewUpload(i, true)), static_cast<int64_t>(NewUpload(i, false))});
    Simulator::Schedule(Seconds(1.0), &ProbeMission, i);
}

// background users: Poisson UDP both ways
void BgUl(uint32_t k, Ptr<Socket> s, double rateBps)
{
    s->SendTo(Make(Hdr{K_BG}, 1200 - TUN), 0, InetSocketAddress(g_net.hostAddr, P_BG_UL));
    Simulator::Schedule(Seconds(g_exp->GetValue() * 1200.0 * 8.0 / rateBps), &BgUl, k, s, rateBps);
}
void BgDl(uint32_t k, Ptr<Socket> s, double rateBps)
{
    s->SendTo(Make(Hdr{K_BG}, 1200 - TUN), 0, InetSocketAddress(g_net.bgAddr[k], P_BG_DL));
    Simulator::Schedule(Seconds(g_exp->GetValue() * 1200.0 * 8.0 / rateBps), &BgDl, k, s, rateBps);
}
void Drain(Ptr<Socket> s)
{
    Address from;
    while (s->RecvFrom(from))
    {
    }
}

void Feedback(uint32_t i)
{
    Drone& d = g_d[i];
    Hdr h;
    h.kind = K_FB;
    h.id = static_cast<uint32_t>(d.fbBytes);
    h.a = static_cast<uint16_t>(std::min(65535.0, d.fbQ * 1000.0));
    h.b = static_cast<uint16_t>(std::min(65535.0, d.fbFirst >= 0 ? (d.fbLast - d.fbFirst) * 1e4 : 0.0));     // active span, 0.1 ms units
    h.c = static_cast<uint16_t>(std::min<uint32_t>(d.fbPkts, 65535));
    h.sub = d.fbAny ? 1 : 0;
    h.t = Simulator::Now().GetSeconds();
    d.c2Host->SendTo(Make(h, 24), 0, InetSocketAddress(g_net.ueAddr[i], P_UE_C2));
    d.fbBytes = 0, d.fbQ = 0, d.fbAny = false, d.fbFirst = d.fbLast = -1, d.fbPkts = 0;
    if (d.minOwd >= 0)
        d.minOwd += 0.0005 * 0.25;          // let the floor drift up slowly (a route or a cell change can raise the base delay)
    Simulator::Schedule(Seconds(0.25), &Feedback, i);
}
void Watchdog(uint32_t i)      // relay: no feedback for a second = the uplink (or the downlink) is gone: halve the pace
{
    Drone& d = g_d[i];
    const double now = Simulator::Now().GetSeconds();
    if (d.lastFb >= 0 && now - d.lastFb > 1.0)
        d.paceBps = std::max(6.4e4, d.paceBps * 0.5);
    Simulator::Schedule(Seconds(0.5), &Watchdog, i);
}

void StartApps(double t0)
{
    Net& n = g_net;
    for (auto& g : n.gens)
        Simulator::Schedule(Seconds(0.5 + 0.02 * g_uni->GetValue()), &WaveformGenerator::Start, g);
    g_d.assign(O.nUes, Drone{});
    for (uint32_t i = 0; i < O.nUes; ++i)
    {
        Drone& d = g_d[i];
        d.i = i;
        d.paceBps = O.paceInitMbps * 1e6;
        d.frameTx = Socket::CreateSocket(n.ues.Get(i), UdpSocketFactory::GetTypeId());
        d.c2Ue = Socket::CreateSocket(n.ues.Get(i), UdpSocketFactory::GetTypeId());
        d.c2Ue->Bind(InetSocketAddress(Ipv4Address::GetAny(), P_UE_C2));
        d.c2Ue->SetRecvCallback(MakeBoundCallback(&RecvUeC2, i));
        d.frameRx = Socket::CreateSocket(n.host.Get(0), UdpSocketFactory::GetTypeId());
        d.frameRx->Bind(InetSocketAddress(Ipv4Address::GetAny(), P_FRAME + i));
        d.frameRx->SetRecvCallback(MakeBoundCallback(&RecvFrame, i));
        d.c2Host = Socket::CreateSocket(n.host.Get(0), UdpSocketFactory::GetTypeId());
        d.c2Host->Bind(InetSocketAddress(Ipv4Address::GetAny(), P_C2 + i));
        d.c2Host->SetRecvCallback(MakeBoundCallback(&RecvHostC2, i));
        const double ph = (i + 0.5) / O.nUes;          // drones are not synchronised: each one's second starts at its own phase
        Simulator::Schedule(Seconds(t0 + ph / O.fps), &Capture, i);
        // MAVLink telemetry (type 1 = GLOBAL_POSITION_INT is the one the controller uses for position)
        const struct
        {
            uint8_t type;
            uint32_t bytes;
            double hz;
        } tel[] = {{0, 21, 1}, {1, 40, 5}, {2, 40, 5}, {3, 43, 1}, {4, 54, 1}, {5, 42, 1}};
        for (const auto& m : tel)
            Simulator::Schedule(Seconds(t0 + ph * 0.2 + 0.013 * m.type), &SendTelem, i, m.type, m.bytes, 1.0 / m.hz);
        Simulator::Schedule(Seconds(t0 + 0.5 * ph), &SendHb, i);
        if (O.pacing)
        {
            Simulator::Schedule(Seconds(t0 + 0.25 * ph), &Feedback, i);
            Simulator::Schedule(Seconds(t0 + 1.0), &Watchdog, i);
        }
    }
    Ptr<Socket> sinkUl = Socket::CreateSocket(n.host.Get(0), UdpSocketFactory::GetTypeId());
    sinkUl->Bind(InetSocketAddress(Ipv4Address::GetAny(), P_BG_UL));
    sinkUl->SetRecvCallback(MakeCallback(&Drain));
    for (uint32_t k = 0; k < n.bg.GetN(); ++k)
    {
        Ptr<Socket> rx = Socket::CreateSocket(n.bg.Get(k), UdpSocketFactory::GetTypeId());
        rx->Bind(InetSocketAddress(Ipv4Address::GetAny(), P_BG_DL));
        rx->SetRecvCallback(MakeCallback(&Drain));
        if (O.bgUlKbps > 0)
            Simulator::Schedule(Seconds(t0 * g_uni->GetValue()), &BgUl, k, Socket::CreateSocket(n.bg.Get(k), UdpSocketFactory::GetTypeId()),
                                O.bgUlKbps * 1000.0);
        if (O.bgDlKbps > 0)
            Simulator::Schedule(Seconds(t0 * g_uni->GetValue()), &BgDl, k, Socket::CreateSocket(n.host.Get(0), UdpSocketFactory::GetTypeId()),
                                O.bgDlKbps * 1000.0);
    }
}

// ------------------------------------------------------------------------------------------------ trace mode
struct SecRow
{
    double x, y, z, ulSinr, dlSinr;
    uint16_t cell;
    uint32_t pktsUp;
    uint64_t bytesRx;
    double pace;
};
std::vector<std::vector<SecRow>> g_sec;
double g_t0 = 5.0, g_tEnd = 0;

void SampleSecond()
{
    for (uint32_t u = 0; u < O.nUes; ++u)
    {
        const Vector p = g_net.ues.Get(u)->GetObject<MobilityModel>()->GetPosition();
        g_sec[u].push_back({p.x, p.y, p.z, g_ulSinrN[u] ? g_ulSinrSum[u] / g_ulSinrN[u] : NAN, g_dlSinrN[u] ? g_dlSinrSum[u] / g_dlSinrN[u] : NAN,
                            g_cell[u], g_d[u].pktsUp, g_d[u].bytesRx, g_d[u].paceBps});
        g_ulSinrSum[u] = g_dlSinrSum[u] = 0;
        g_ulSinrN[u] = g_dlSinrN[u] = 0;
    }
    if (Simulator::Now().GetSeconds() + 1.0 < g_tEnd + 1e-9)
        Simulator::Schedule(Seconds(1.0), &SampleSecond);
}

// survey-like paths at 120 m: full-width straight tracks (as a sweep flies), random waypoints (as a planner retargets), hovers
void PlanFlight(Ptr<WaypointMobilityModel> m, double tStart, double tEnd)
{
    double t = 0, x = 2500 + (g_uni->GetValue() - 0.5) * 60, y = 2500 + (g_uni->GetValue() - 0.5) * 60;
    m->AddWaypoint(Waypoint(Seconds(t), Vector(x, y, SURVEY_Z)));
    t = tStart;
    m->AddWaypoint(Waypoint(Seconds(t), Vector(x, y, SURVEY_Z)));
    auto go = [&](double nx, double ny) {
        t += std::max(std::hypot(nx - x, ny - y) / 15.0, 1.0);
        x = nx, y = ny;
        m->AddWaypoint(Waypoint(Seconds(t), Vector(x, y, SURVEY_Z)));
    };
    while (t < tEnd)
    {
        const double r = g_uni->GetValue();
        if (r < 0.45)      // a track across the square at a uniform y (the edges get as much time as the centre)
        {
            const double ty = g_uni->GetValue() * WORLD_M;
            const bool lr = g_uni->GetValue() < 0.5;
            go(lr ? 0.0 : WORLD_M, ty);
            go(lr ? WORLD_M : 0.0, ty);
        }
        else if (r < 0.85)
            go(g_uni->GetValue() * WORLD_M, g_uni->GetValue() * WORLD_M);
        else
        {
            t += 5.0 + 25.0 * g_uni->GetValue();
            m->AddWaypoint(Waypoint(Seconds(t), Vector(x, y, SURVEY_Z)));
        }
    }
}

void WriteF32(const std::string& path, const std::vector<std::vector<float>>& rows, size_t cols)
{
    std::ofstream f(path, std::ios::binary);
    for (auto r : rows)
    {
        r.resize(cols, -2.0f);      // -2 = not sent (past the end), -1 = lost
        f.write(reinterpret_cast<const char*>(r.data()), cols * sizeof(float));
    }
}

int RunTrace()
{
    Build(true);
    g_tEnd = g_t0 + O.duration;
    for (uint32_t i = 0; i < O.nUes; ++i)
        PlanFlight(g_net.ues.Get(i)->GetObject<WaypointMobilityModel>(), g_t0, g_tEnd + 5);
    Attach();
    StartApps(g_t0);
    for (uint32_t i = 0; i < O.nUes; ++i)
        Simulator::Schedule(Seconds(g_t0 + 0.5 * (i + 0.5) / O.nUes), &ProbeMission, i);
    g_sec.assign(O.nUes, {});
    g_probeUp.assign(O.nUes, {});
    Simulator::Schedule(Seconds(g_t0), &SampleSecond);
    Simulator::Schedule(Seconds(g_t0 - 0.5), &HookRlc);
    Simulator::Stop(Seconds(g_tEnd + O.frameTimeout + 1.0));
    Simulator::Run();

    const size_t secs = static_cast<size_t>(O.duration);
    std::ofstream fr(O.out + ".frames.csv");
    fr << "ue,frame,capture_s,done_s,bytes,pkts,status\n" << std::fixed << std::setprecision(4);
    for (uint32_t i = 0; i < O.nUes; ++i)
    {
        auto recs = g_d[i].recs;
        std::sort(recs.begin(), recs.end(), [](const FrameRec& a, const FrameRec& b) { return a.id < b.id; });
        for (const auto& r : recs)
            if (r.t >= g_t0 && r.t < g_tEnd)
                fr << i << ',' << r.id << ',' << r.t - g_t0 << ',' << (r.done >= 0 ? r.done - g_t0 : -1.0) << ',' << r.bytes << ',' << r.pkts << ','
                   << r.status << '\n';
    }
    std::vector<std::vector<float>> tel(O.nUes), misA(O.nUes), misN(O.nUes), misR(O.nUes), hb(O.nUes);
    for (uint32_t i = 0; i < O.nUes; ++i)
    {
        for (const auto& e : g_d[i].telemDelay)
            if (e[0] >= g_t0 && e[0] < g_tEnd)
                tel[i].push_back(static_cast<float>(e[1] < 0 ? -1.0 : e[1] * 1000.0));
        for (const auto& pr : g_probeUp[i])
        {
            const Upload& a = g_up[pr[0]];
            const Upload& b = g_up[pr[1]];
            if (a.t0 < g_t0 || a.t0 >= g_tEnd)
                continue;
            misA[i].push_back(static_cast<float>(a.done < 0 ? -1.0 : (a.done - a.t0) * 1000.0));      // -1 failed (or unresolved at the end)
            misN[i].push_back(static_cast<float>(b.done < 0 ? -1.0 : (b.done - b.t0) * 1000.0));
            misR[i].push_back(static_cast<float>(a.rtx));
        }
        for (const auto& e : g_d[i].hbDelay)
            if (e[0] >= g_t0 && e[0] < g_tEnd)
                hb[i].push_back(static_cast<float>(e[1] < 0 ? -1.0 : e[1] * 1000.0));
    }
    WriteF32(O.out + ".telem.f32", tel, secs * 5);
    WriteF32(O.out + ".mission_arq.f32", misA, secs);
    WriteF32(O.out + ".mission_none.f32", misN, secs);
    WriteF32(O.out + ".mission_rtx.f32", misR, secs);
    WriteF32(O.out + ".hb.f32", hb, secs);
    std::ofstream s(O.out + ".sec.csv");
    s << "ue,sec,x,y,z,cell,ul_sinr_db,dl_sinr_db,pkts_up,bytes_rx,pace_kbps\n" << std::fixed << std::setprecision(2);
    for (uint32_t i = 0; i < O.nUes; ++i)
    {
        uint32_t prev = 0;
        uint64_t prevB = 0;
        for (size_t k = 0; k < g_sec[i].size() && k < secs; ++k)
        {
            const auto& r = g_sec[i][k];
            s << i << ',' << k << ',' << r.x << ',' << r.y << ',' << r.z << ',' << r.cell << ',' << r.ulSinr << ',' << r.dlSinr << ','
              << (r.pktsUp - prev) << ',' << (r.bytesRx - prevB) << ',' << r.pace / 1000.0 << '\n';
            prev = r.pktsUp;
            prevB = r.bytesRx;
        }
    }
    uint32_t ho = 0, rlf = 0, hof = 0;
    for (uint32_t i = 0; i < O.nUes; ++i)
        ho += g_handovers[i], rlf += g_rlf[i], hof += g_hoFail[i];
    json lc = json::object();
    for (auto& [k, v] : g_lcBytes)
        lc[std::to_string(k.first) + ":" + std::to_string(k.second)] = v;
    std::ofstream js(O.out + ".json");
    js << json{{"n_ues", O.nUes}, {"duration_s", O.duration}, {"seed", O.seed}, {"run", O.run}, {"sites", O.sites}, {"bg_ues", g_net.bg.GetN()}, {"neighbours", O.neighbours}, {"interferers", g_net.gens.size()},
               {"handovers", ho}, {"rlf", rlf}, {"handover_failures", hof}, {"transport", O.transport}, {"pacing", O.pacing}, {"ctrl_error", O.ctrlError}, {"p0", O.p0}, {"alpha", O.alpha}, {"excess_db", O.excessDb}, {"nb_ul_load", O.nbUlLoad}, {"nb_dl_load", O.nbDlLoad}, {"rlc_kb", O.rlcKb}, {"fps", O.fps}, {"ns3", "3.41"},
               {"telem_hz", 5}, {"mission_probe_hz", 1}, {"mission_items", O.missionItems}, {"mission_retry_s", O.missionRetryS},
               {"mission_retries", O.missionRetries}, {"mission_wait_s", O.missionWaitS}, {"ul_rlc_bytes_by_lcid", lc}}
              .dump()
       << "\n";
    Simulator::Destroy();
    return 0;
}

// ------------------------------------------------------------------------------------------------ daemon mode
int RunDaemon()
{
    Build(false);
    for (uint32_t i = 0; i < O.nUes; ++i)
        g_net.ues.Get(i)->GetObject<MobilityModel>()->SetPosition(Vector(2500, 2500, SURVEY_Z));
    Attach();
    StartApps(g_t0);
    Simulator::Stop(Seconds(g_t0));
    Simulator::Run();
    std::cout << json{{"ready", true}, {"t", Simulator::Now().GetSeconds()}}.dump() << std::endl;
    std::vector<Vector> prev(O.nUes, Vector(2500, 2500, SURVEY_Z));
    std::string line;
    while (std::getline(std::cin, line))
    {
        json req = json::parse(line, nullptr, false);
        if (req.is_discarded() || req.value("cmd", "") == "quit")
            break;
        const double t = Simulator::Now().GetSeconds();
        const bool arq = req.value("cmd_arq", O.cmdArq);
        std::vector<int> cmdId(O.nUes, -1);
        for (uint32_t i = 0; i < O.nUes; ++i)
        {
            Drone& d = g_d[i];
            Vector p(req["pos"][i][0].get<double>(), req["pos"][i][1].get<double>(), req["pos"][i][2].get<double>());
            Ptr<ConstantVelocityMobilityModel> m = g_net.ues.Get(i)->GetObject<ConstantVelocityMobilityModel>();
            m->SetPosition(p);
            m->SetVelocity(Vector(p.x - prev[i].x, p.y - prev[i].y, p.z - prev[i].z));
            prev[i] = p;
            d.airborne = req["air"][i].get<bool>();
            d.resolved.clear(), d.newFrames.clear();
            if (req.contains("commands") && req["commands"][i].get<bool>())
                cmdId[i] = static_cast<int>(NewUpload(i, arq));
        }
        Simulator::Stop(Seconds(1.0));
        Simulator::Run();
        const double now = Simulator::Now().GetSeconds();
        json out;
        out["t"] = t;
        json drones = json::array();
        for (uint32_t i = 0; i < O.nUes; ++i)
        {
            Drone& d = g_d[i];
            json fr = json::array();
            for (const auto& r : d.newFrames)
                fr.push_back({r.id, r.t, r.done, r.bytes, r.pkts, r.status});
            json rs = json::array();
            for (auto& e : d.resolved)
                rs.push_back({static_cast<int64_t>(e[0]), e[1], static_cast<int>(e[2])});
            drones.push_back({{"frames", fr}, {"cmd_id", cmdId[i]}, {"missions", rs},
                              {"pos_age_s", d.lastPosGen < 0 ? 1e9 : now - d.lastPosGen}, {"hb_age_s", d.lastHbRx < 0 ? 1e9 : now - d.lastHbRx},
                              {"cell", g_cell[i]}, {"ul_sinr_db", g_ulSinrN[i] ? g_ulSinrSum[i] / g_ulSinrN[i] : 0.0},
                              {"dl_sinr_db", g_dlSinrN[i] ? g_dlSinrSum[i] / g_dlSinrN[i] : 0.0}, {"pkts_up", d.pktsUp},
                              {"handovers", g_handovers[i]}, {"rlf", g_rlf[i]}});
            g_ulSinrSum[i] = g_dlSinrSum[i] = 0;
            g_ulSinrN[i] = g_dlSinrN[i] = 0;
        }
        out["drones"] = drones;
        std::cout << out.dump() << std::endl;
    }
    Simulator::Destroy();
    return 0;
}
} // namespace

int main(int argc, char* argv[])
{
    CommandLine cmd(__FILE__);
    cmd.AddValue("mode", "trace | daemon", O.mode);
    cmd.AddValue("out", "trace mode: output prefix", O.out);
    cmd.AddValue("n-ues", "drones", O.nUes);
    cmd.AddValue("sites", "12 (serving + neighbours) | 2 (paper 2)", O.sites);
    cmd.AddValue("bg-ues-per-site", "background ground users per serving cell (every cell with --neighbours real)", O.bgPerSite);
    cmd.AddValue("neighbours", "waveform (neighbour cells' users as interference) | real (real users everywhere: slow)", O.neighbours);
    cmd.AddValue("nb-ul-load", "neighbour cells' uplink activity (fraction of time)", O.nbUlLoad);
    cmd.AddValue("nb-dl-load", "neighbour cells' downlink activity (fraction of time)", O.nbDlLoad);
    cmd.AddValue("nb-ul-users", "uplink interferers per neighbour cell", O.nbUlUsers);
    cmd.AddValue("bg-ul-kbps", "offered uplink per background user (kb/s)", O.bgUlKbps);
    cmd.AddValue("bg-dl-kbps", "offered downlink per background user (kb/s)", O.bgDlKbps);
    cmd.AddValue("excess-db", "tier excess path loss for aerial UEs (dB)", O.excessDb);
    cmd.AddValue("p0-dbm", "uplink power control P0_PUSCH (dBm)", O.p0);
    cmd.AddValue("alpha", "uplink power control alpha", O.alpha);
    cmd.AddValue("ttt-ms", "handover time to trigger (ms)", O.tttMs);
    cmd.AddValue("hyst-db", "handover hysteresis (dB)", O.hystDb);
    cmd.AddValue("rlc-buffer-kb", "RLC UM transmit buffer (kB)", O.rlcKb);
    cmd.AddValue("discard-ms", "RLC discard timer (ms)", O.discardMs);
    cmd.AddValue("ctrl-error", "LENA's PDCCH error model (default off: it has no aggregation-level adaptation and lost ~7 % of small downlink packets "
                 "at 7-25 dB mean DL SINR with 12 masts in view; true = the pessimistic sensitivity case)", O.ctrlError);
    cmd.AddValue("ideal-rrc", "LENA ideal RRC (false = RRC messages over the air)", O.idealRrc);
    cmd.AddValue("backhaul-owd-ms", "PGW -> controller one-way delay (ms)", O.owdMs);
    cmd.AddValue("backhaul-mbps", "PGW -> controller rate (Mb/s)", O.bwMbps);
    cmd.AddValue("paper2-loss", "comparison mode: paper 2's iid loss on the controller link", O.paper2Loss);
    cmd.AddValue("paper2-bw", "comparison mode: paper 2's controller-link rate cap (Mb/s)", O.paper2Bw);
    cmd.AddValue("fading", "LENA fading trace (.fad); empty = none", O.fading);
    cmd.AddValue("shadow-dcor-m", "shadowing decorrelation distance (m)", O.dcor);
    cmd.AddValue("fps", "camera frames per second sent", O.fps);
    cmd.AddValue("frame-mu", "frame size lognormal mu (ln bytes)", O.frameMu);
    cmd.AddValue("frame-sigma", "frame size lognormal sigma", O.frameSigma);
    cmd.AddValue("chunk-b", "chunk payload bytes", O.chunkB);
    cmd.AddValue("transport", "none | fec | repair | fecrepair (fixed --fec-ratio) | adaptive (adaptive parity + repair)", O.transport);
    cmd.AddValue("fec-ratio", "fixed parity ratio (transport fec)", O.fecRatio);
    cmd.AddValue("repair-rounds", "NACK rounds per frame", O.repairRounds);
    cmd.AddValue("frame-timeout-s", "a frame is given up this long after capture", O.frameTimeout);
    cmd.AddValue("pacing", "relay paces frame chunks at 1.25 x the measured goodput (false = burst the whole frame into the modem)", O.pacing);
    cmd.AddValue("cmd-arq", "daemon default: mission uploads with the protocol's retries", O.cmdArq);
    cmd.AddValue("mission-items", "sweep waypoints per upload", O.missionItems);
    cmd.AddValue("mission-retry-s", "retry timeout per mission message (QGroundControl: 0.25 s)", O.missionRetryS);
    cmd.AddValue("mission-retries", "retries per mission message (QGroundControl: 5)", O.missionRetries);
    cmd.AddValue("mission-wait-s", "without retries: how long the ground waits for each answer", O.missionWaitS);
    cmd.AddValue("duration", "trace mode: seconds", O.duration);
    cmd.AddValue("seed", "RNG seed", O.seed);
    cmd.AddValue("run", "RNG run", O.run);
    cmd.Parse(argc, argv);
    if (O.transport != "none" && O.transport != "fec" && O.transport != "repair" && O.transport != "fecrepair" && O.transport != "adaptive")
    {
        std::cerr << "unknown --transport " << O.transport << "\n";
        return 2;
    }
    RngSeedManager::SetSeed(O.seed);
    RngSeedManager::SetRun(O.run);
    g_norm = CreateObject<NormalRandomVariable>();
    g_norm->SetAttribute("Mean", DoubleValue(0.0));
    g_norm->SetAttribute("Variance", DoubleValue(1.0));
    g_uni = CreateObject<UniformRandomVariable>();
    g_exp = CreateObject<ExponentialRandomVariable>();
    g_exp->SetAttribute("Mean", DoubleValue(1.0));
    if (O.mode == "trace")
        return RunTrace();
    if (O.mode == "daemon")
        return RunDaemon();
    std::cerr << "unknown --mode " << O.mode << "\n";
    return 2;
}
