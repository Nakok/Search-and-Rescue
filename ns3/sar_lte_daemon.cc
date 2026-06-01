/**
 * sar_lte_daemon.cc -- ns-3 LENA/EPC LTE daemon for SAR workloads.
 *
 * This daemon runs a persistent LTE simulation and serves per-tick link and
 * payload transport reports over a Unix domain socket.
 *
 * Key properties:
 * - Full LTE stack via LteHelper + PointToPointEpcHelper.
 * - Configurable MAC scheduler (default: PfFfMacScheduler).
 * - Configurable fading model (default: TraceFadingLossModel).
 * - 8x8 km two-site topology by default.
 */

#include <arpa/inet.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "ns3/applications-module.h"
#include "ns3/command-line.h"
#include "ns3/core-module.h"
#include "ns3/flow-monitor-helper.h"
#include "ns3/ipv4-flow-classifier.h"
#include "ns3/internet-module.h"
#include "ns3/lte-module.h"
#include "ns3/mobility-module.h"
#include "ns3/network-module.h"
#include "ns3/point-to-point-module.h"

using json = nlohmann::json;
using namespace ns3;

static constexpr uint32_t MAX_MSG_BYTES = 4 * 1024 * 1024;
static constexpr uint16_t PORT_BASE = 5000;

static bool send_all(int fd, const uint8_t* buf, size_t len)
{
    size_t sent = 0;
    while (sent < len)
    {
        const ssize_t n = ::write(fd, buf + sent, len - sent);
        if (n <= 0)
        {
            return false;
        }
        sent += static_cast<size_t>(n);
    }
    return true;
}

static bool recv_all(int fd, uint8_t* buf, size_t len)
{
    size_t got = 0;
    while (got < len)
    {
        const ssize_t n = ::read(fd, buf + got, len - got);
        if (n <= 0)
        {
            return false;
        }
        got += static_cast<size_t>(n);
    }
    return true;
}

static bool send_json(int fd, const json& j)
{
    const std::string body = j.dump();
    const uint32_t hdr = htonl(static_cast<uint32_t>(body.size()));
    if (!send_all(fd, reinterpret_cast<const uint8_t*>(&hdr), 4))
    {
        return false;
    }
    return send_all(fd, reinterpret_cast<const uint8_t*>(body.data()), body.size());
}

static bool recv_json(int fd, json& j)
{
    uint32_t hdr = 0;
    if (!recv_all(fd, reinterpret_cast<uint8_t*>(&hdr), 4))
    {
        return false;
    }
    const uint32_t len = ntohl(hdr);
    if (len == 0 || len > MAX_MSG_BYTES)
    {
        return false;
    }
    std::vector<uint8_t> buf(len);
    if (!recv_all(fd, buf.data(), len))
    {
        return false;
    }
    try
    {
        j = json::parse(buf.begin(), buf.end());
    }
    catch (...)
    {
        return false;
    }
    return true;
}

static int cqi_from_rate(double mbps)
{
    // Coarse map for reporting consistency.
    static const double cqi_rate[16] = {
        0.0, 0.3, 0.6, 1.2, 2.0, 3.0, 4.0, 5.5,
        7.0, 9.0, 11.0, 13.5, 16.0, 19.0, 22.0, 25.0,
    };
    for (int cqi = 15; cqi >= 0; --cqi)
    {
        if (mbps >= cqi_rate[cqi])
        {
            return cqi;
        }
    }
    return 0;
}

static double sinr_from_cqi(int cqi)
{
    static const double cqi_sinr[16] = {
        -7.0, -6.0, -4.0, -2.0, 0.0, 2.0, 4.0, 6.0,
        8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 22.0,
    };
    cqi = std::max(0, std::min(15, cqi));
    return cqi_sinr[cqi];
}

struct TickStats
{
    double throughput_mbps = 0.0;
    double mean_delay_ms = 50.0;
    double bler = 0.1;
};

int main(int argc, char* argv[])
{
    std::string sockPath = "/tmp/ppo_sar_ns3.sock";
    uint32_t nUes = 3;
    uint32_t nEnbs = 2;
    double isdM = 4000.0;
    double dtS = 5.0;
    double areaSizeM = 8000.0;
    double enbTxDbm = 46.0;
    double ueTxDbm = 23.0;
    double plExp = 3.0;
    double plRefDb = 90.0;
    double plRefDist = 100.0;
    int dlBw = 50;
    double extraLatMs = 0.0;
    bool withEpc = true;
    std::string scheduler = "PfFfMacScheduler";
    bool enableFading = true;
    bool enableShadowing = true;
    std::string fadingModel = "TraceFadingLossModel";
    std::string pathLossModel = "LogDistancePropagationLossModel";

    CommandLine cmd(__FILE__);
    cmd.AddValue("sock", "Unix domain socket path", sockPath);
    cmd.AddValue("n-ues", "Number of UEs", nUes);
    cmd.AddValue("n-enbs", "Number of eNBs", nEnbs);
    cmd.AddValue("isd", "Inter-site distance (m)", isdM);
    cmd.AddValue("dt", "Sim-time per tick (s)", dtS);
    cmd.AddValue("area", "World side length (m)", areaSizeM);
    cmd.AddValue("enb-tx", "eNB Tx power (dBm)", enbTxDbm);
    cmd.AddValue("ue-tx", "UE Tx power (dBm)", ueTxDbm);
    cmd.AddValue("pl-exp", "Path loss exponent", plExp);
    cmd.AddValue("pl-ref-db", "Path loss at reference distance", plRefDb);
    cmd.AddValue("pl-ref-dist", "Path loss reference distance", plRefDist);
    cmd.AddValue("dl-bw", "DL bandwidth in RB", dlBw);
    cmd.AddValue("extra-lat", "Extra latency (ms)", extraLatMs);
    cmd.AddValue("with-epc", "Enable EPC path", withEpc);
    cmd.AddValue("scheduler", "LTE MAC scheduler name", scheduler);
    cmd.AddValue("enable-fading", "Enable fading model", enableFading);
    cmd.AddValue("enable-shadowing", "Enable shadowing", enableShadowing);
    cmd.AddValue("fading-model", "Fading model type", fadingModel);
    cmd.AddValue("path-loss-model", "Path loss model type", pathLossModel);
    cmd.Parse(argc, argv);

    if (nEnbs < 1)
    {
        nEnbs = 1;
    }

    std::string schedulerType = scheduler;
    if (schedulerType.find("ns3::") != 0)
    {
        schedulerType = "ns3::" + schedulerType;
    }
    std::string fadingType = fadingModel;
    if (fadingType.find("ns3::") != 0)
    {
        fadingType = "ns3::" + fadingType;
    }
    std::string pathLossType = pathLossModel;
    if (pathLossType.find("ns3::") != 0)
    {
        pathLossType = "ns3::" + pathLossType;
    }

    Ptr<PointToPointEpcHelper> epcHelper = CreateObject<PointToPointEpcHelper>();
    Ptr<LteHelper> lteHelper = CreateObject<LteHelper>();
    lteHelper->SetSchedulerType(schedulerType);
    lteHelper->SetEpcHelper(epcHelper);
    lteHelper->SetPathlossModelType(TypeId::LookupByName(pathLossType));
    // Attribute set is model-specific. LogDistance has Exponent / Reference*
    // attributes; ThreeGpp* models (Rma, Uma, Umi, etc.) do not — setting
    // them would assert. Apply the legacy attributes only when relevant.
    if (pathLossType.find("LogDistance") != std::string::npos)
    {
        lteHelper->SetPathlossModelAttribute("Exponent", DoubleValue(plExp));
        lteHelper->SetPathlossModelAttribute("ReferenceDistance", DoubleValue(plRefDist));
        lteHelper->SetPathlossModelAttribute("ReferenceLoss", DoubleValue(plRefDb));
    }
    lteHelper->SetEnbDeviceAttribute("DlBandwidth", UintegerValue(static_cast<uint16_t>(dlBw)));
    lteHelper->SetEnbDeviceAttribute("UlBandwidth", UintegerValue(static_cast<uint16_t>(dlBw)));
    lteHelper->SetEnbDeviceAttribute("DlEarfcn", UintegerValue(6300));
    lteHelper->SetEnbDeviceAttribute("UlEarfcn", UintegerValue(24300));

    if (enableFading)
    {
        lteHelper->SetFadingModel(fadingType);
    }

    if (!enableShadowing)
    {
        Config::SetDefault("ns3::LteSpectrumPropagationLossModel::ShadowingEnabled", BooleanValue(false));
    }

    NodeContainer enbNodes;
    enbNodes.Create(nEnbs);
    NodeContainer ueNodes;
    ueNodes.Create(nUes);
    NodeContainer remoteHostContainer;
    remoteHostContainer.Create(1);

    InternetStackHelper internet;
    internet.Install(ueNodes);
    internet.Install(remoteHostContainer);

    Ptr<Node> pgw = epcHelper->GetPgwNode();
    PointToPointHelper p2ph;
    p2ph.SetDeviceAttribute("DataRate", DataRateValue(DataRate("100Gb/s")));
    p2ph.SetChannelAttribute("Delay", TimeValue(Seconds(0.001)));
    NetDeviceContainer internetDevices = p2ph.Install(pgw, remoteHostContainer.Get(0));

    Ipv4AddressHelper ipv4h;
    ipv4h.SetBase("1.0.0.0", "255.0.0.0");
    Ipv4InterfaceContainer internetIpIfaces = ipv4h.Assign(internetDevices);
    Ipv4Address remoteHostAddr = internetIpIfaces.GetAddress(1);

    Ipv4StaticRoutingHelper ipv4RoutingHelper;
    Ptr<Ipv4StaticRouting> remoteHostStaticRouting = ipv4RoutingHelper.GetStaticRouting(
        remoteHostContainer.Get(0)->GetObject<Ipv4>());
    remoteHostStaticRouting->AddNetworkRouteTo(Ipv4Address("7.0.0.0"), Ipv4Mask("255.0.0.0"), 1);

    MobilityHelper enbMobility;
    enbMobility.SetMobilityModel("ns3::ConstantPositionMobilityModel");
    enbMobility.Install(enbNodes);

    if (nEnbs == 2)
    {
        enbNodes.Get(0)->GetObject<MobilityModel>()->SetPosition(Vector(areaSizeM * 0.25, areaSizeM * 0.50, 30.0));
        enbNodes.Get(1)->GetObject<MobilityModel>()->SetPosition(Vector(areaSizeM * 0.75, areaSizeM * 0.50, 30.0));
    }
    else
    {
        uint32_t gridN = static_cast<uint32_t>(std::ceil(std::sqrt(static_cast<double>(nEnbs))));
        uint32_t idx = 0;
        for (uint32_t r = 0; r < gridN && idx < nEnbs; ++r)
        {
            for (uint32_t c = 0; c < gridN && idx < nEnbs; ++c)
            {
                const double x = (c + 0.5) * isdM;
                const double y = (r + 0.5) * isdM;
                enbNodes.Get(idx)->GetObject<MobilityModel>()->SetPosition(Vector(x, y, 30.0));
                ++idx;
            }
        }
    }

    MobilityHelper ueMobility;
    ueMobility.SetMobilityModel("ns3::ConstantPositionMobilityModel");
    ueMobility.Install(ueNodes);
    for (uint32_t i = 0; i < nUes; ++i)
    {
        double x = ((i + 1.0) / (nUes + 1.0)) * areaSizeM;
        ueNodes.Get(i)->GetObject<MobilityModel>()->SetPosition(Vector(x, areaSizeM * 0.5, 120.0));
    }

    NetDeviceContainer enbDevs = lteHelper->InstallEnbDevice(enbNodes);
    NetDeviceContainer ueDevs = lteHelper->InstallUeDevice(ueNodes);

    Ipv4InterfaceContainer ueIfaces = epcHelper->AssignUeIpv4Address(NetDeviceContainer(ueDevs));

    for (uint32_t u = 0; u < nUes; ++u)
    {
        double bestDist = std::numeric_limits<double>::max();
        uint32_t bestEnb = 0;
        Vector up = ueNodes.Get(u)->GetObject<MobilityModel>()->GetPosition();
        for (uint32_t e = 0; e < nEnbs; ++e)
        {
            Vector ep = enbNodes.Get(e)->GetObject<MobilityModel>()->GetPosition();
            const double d = CalculateDistance(up, ep);
            if (d < bestDist)
            {
                bestDist = d;
                bestEnb = e;
            }
        }
        lteHelper->Attach(ueDevs.Get(u), enbDevs.Get(bestEnb));

        Ptr<Ipv4StaticRouting> ueStaticRouting = ipv4RoutingHelper.GetStaticRouting(ueNodes.Get(u)->GetObject<Ipv4>());
        ueStaticRouting->SetDefaultRoute(epcHelper->GetUeDefaultGatewayAddress(), 1);

        EpsBearer bearer(EpsBearer::NGBR_VIDEO_TCP_DEFAULT);
        lteHelper->ActivateDedicatedEpsBearer(ueDevs.Get(u), bearer, EpcTft::Default());
    }

    ApplicationContainer sinkApps;
    ApplicationContainer clientApps;
    for (uint32_t u = 0; u < nUes; ++u)
    {
        const uint16_t port = PORT_BASE + static_cast<uint16_t>(u);
        PacketSinkHelper sinkHelper("ns3::UdpSocketFactory", InetSocketAddress(Ipv4Address::GetAny(), port));
        sinkApps.Add(sinkHelper.Install(remoteHostContainer.Get(0)));

        OnOffHelper onOff("ns3::UdpSocketFactory", InetSocketAddress(remoteHostAddr, port));
        onOff.SetConstantRate(DataRate("15Mb/s"), 512);
        onOff.SetAttribute("StartTime", TimeValue(Seconds(0.1)));
        onOff.SetAttribute("StopTime", TimeValue(Seconds(36000.0)));
        clientApps.Add(onOff.Install(ueNodes.Get(u)));
    }

    sinkApps.Start(Seconds(0.05));
    sinkApps.Stop(Seconds(36000.0));
    clientApps.Start(Seconds(0.1));
    clientApps.Stop(Seconds(36000.0));

    FlowMonitorHelper flowHelper;
    Ptr<FlowMonitor> flowMon = flowHelper.InstallAll();
    Ptr<Ipv4FlowClassifier> classifier = DynamicCast<Ipv4FlowClassifier>(flowHelper.GetClassifier());

    std::vector<uint64_t> prevTxBytes(nUes, 0);
    std::vector<uint64_t> prevRxBytes(nUes, 0);
    std::vector<uint64_t> prevTxPkts(nUes, 0);
    std::vector<uint64_t> prevRxPkts(nUes, 0);
    std::vector<double> prevDelayS(nUes, 0.0);

    std::mt19937 rng(static_cast<uint32_t>(::getpid()));
    std::uniform_real_distribution<double> unif01(0.0, 1.0);

    ::unlink(sockPath.c_str());
    const int srvFd = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (srvFd < 0)
    {
        std::cerr << "[sar-lte-daemon] socket() failed: " << std::strerror(errno) << "\n";
        return 1;
    }
    struct sockaddr_un addr {};
    addr.sun_family = AF_UNIX;
    std::strncpy(addr.sun_path, sockPath.c_str(), sizeof(addr.sun_path) - 1);
    if (::bind(srvFd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) < 0)
    {
        std::cerr << "[sar-lte-daemon] bind() failed: " << std::strerror(errno) << "\n";
        ::close(srvFd);
        return 1;
    }
    ::listen(srvFd, 1);

    std::cout << "[sar-lte-daemon] ready"
              << " sock=" << sockPath
              << " n_ues=" << nUes
              << " n_enbs=" << nEnbs
              << " scheduler=" << schedulerType
              << " fading=" << (enableFading ? "on" : "off")
              << " epc=" << (withEpc ? "on" : "off")
              << "\n" << std::flush;

    double simNow = 0.0;

    while (true)
    {
        const int cliFd = ::accept(srvFd, nullptr, nullptr);
        if (cliFd < 0)
        {
            break;
        }

        bool session = true;
        while (session)
        {
            json req;
            if (!recv_json(cliFd, req))
            {
                session = false;
                break;
            }
            if (req.value("type", std::string{}) != "tick")
            {
                session = false;
                break;
            }

            for (const auto& d : req.value("drones", json::array()))
            {
                const int id = d.value("id", -1);
                if (id < 0 || id >= static_cast<int>(nUes))
                {
                    continue;
                }
                ueNodes.Get(static_cast<uint32_t>(id))
                    ->GetObject<MobilityModel>()
                    ->SetPosition(Vector(d.value("x", 0.0), d.value("y", 0.0), d.value("z", 120.0)));
            }

            const double curNow = Simulator::Now().GetSeconds();
            const double nextNow = std::max(curNow, simNow) + dtS;
            const double runForS = std::max(0.0, nextNow - curNow);
            Simulator::Stop(Seconds(runForS));
            Simulator::Run();
            simNow = nextNow;

            flowMon->CheckForLostPackets();
            auto stats = flowMon->GetFlowStats();

            std::vector<TickStats> perUe(nUes);
            std::vector<double> servingDistanceM(nUes, 0.0);

            for (uint32_t u = 0; u < nUes; ++u)
            {
                uint64_t txBytes = 0;
                uint64_t rxBytes = 0;
                uint64_t txPkts = 0;
                uint64_t rxPkts = 0;
                double delayS = 0.0;

                for (const auto& kv : stats)
                {
                    const auto fiveTuple = classifier->FindFlow(kv.first);
                    if (fiveTuple.sourceAddress != ueIfaces.GetAddress(u))
                    {
                        continue;
                    }
                    txBytes += kv.second.txBytes;
                    rxBytes += kv.second.rxBytes;
                    txPkts += kv.second.txPackets;
                    rxPkts += kv.second.rxPackets;
                    delayS += kv.second.delaySum.GetSeconds();
                }

                const uint64_t dRxBytes = rxBytes - prevRxBytes[u];
                const uint64_t dTxPkts = txPkts - prevTxPkts[u];
                const uint64_t dRxPkts = rxPkts - prevRxPkts[u];
                const double dDelayS = delayS - prevDelayS[u];

                prevTxBytes[u] = txBytes;
                prevRxBytes[u] = rxBytes;
                prevTxPkts[u] = txPkts;
                prevRxPkts[u] = rxPkts;
                prevDelayS[u] = delayS;

                const double thrMbps = (static_cast<double>(dRxBytes) * 8.0) / std::max(1e-6, dtS) / 1e6;
                double meanDelayMs = 30.0 + extraLatMs;
                if (dRxPkts > 0)
                {
                    meanDelayMs = (dDelayS / static_cast<double>(dRxPkts)) * 1000.0 + extraLatMs;
                }

                double pdr = 1.0;
                if (dTxPkts > 0)
                {
                    pdr = static_cast<double>(dRxPkts) / static_cast<double>(dTxPkts);
                }
                pdr = std::max(0.0, std::min(1.0, pdr));

                perUe[u].throughput_mbps = thrMbps;
                perUe[u].mean_delay_ms = meanDelayMs;
                perUe[u].bler = std::max(0.001, std::min(0.95, 1.0 - pdr));

                Vector up = ueNodes.Get(u)->GetObject<MobilityModel>()->GetPosition();
                double bestDist = std::numeric_limits<double>::max();
                for (uint32_t e = 0; e < nEnbs; ++e)
                {
                    Vector ep = enbNodes.Get(e)->GetObject<MobilityModel>()->GetPosition();
                    bestDist = std::min(bestDist, CalculateDistance(up, ep));
                }
                servingDistanceM[u] = bestDist;
            }

            json links = json::array();
            for (uint32_t u = 0; u < nUes; ++u)
            {
                const int cqi = cqi_from_rate(perUe[u].throughput_mbps);
                const double sinr = sinr_from_cqi(cqi);
                links.push_back({
                    {"drone_id", static_cast<int>(u)},
                    {"sinr_db", sinr},
                    {"cqi", cqi},
                    {"rtt_ms", perUe[u].mean_delay_ms},
                    {"bler", perUe[u].bler},
                    {"throughput_mbps", perUe[u].throughput_mbps},
                    {"serving_distance_m", servingDistanceM[u]},
                });
            }

            json delivered = json::array();
            json dropped = json::array();
            for (const auto& p : req.value("payloads", json::array()))
            {
                const std::string pid = p.value("payload_id", std::string{});
                const int did = p.value("drone_id", -1);
                if (did < 0 || did >= static_cast<int>(nUes))
                {
                    dropped.push_back({
                        {"payload_id", pid},
                        {"drone_id", did},
                        {"reason", "invalid_drone"},
                    });
                    continue;
                }
                const double dropProb = std::max(0.0, std::min(0.99, perUe[did].bler));
                if (unif01(rng) < dropProb)
                {
                    dropped.push_back({
                        {"payload_id", pid},
                        {"drone_id", did},
                        {"reason", "radio_drop"},
                    });
                    continue;
                }
                const double jitter = 0.95 + 0.1 * unif01(rng);
                delivered.push_back({
                    {"payload_id", pid},
                    {"drone_id", did},
                    {"latency_ms", perUe[did].mean_delay_ms * jitter},
                });
            }

            const json report = {
                {"type", "report"},
                {"t_s", simNow},
                {"links", links},
                {"delivered", delivered},
                {"dropped", dropped},
            };
            if (!send_json(cliFd, report))
            {
                session = false;
                break;
            }
        }

        ::close(cliFd);
    }

    ::close(srvFd);
    ::unlink(sockPath.c_str());
    Simulator::Destroy();
    return 0;
}
