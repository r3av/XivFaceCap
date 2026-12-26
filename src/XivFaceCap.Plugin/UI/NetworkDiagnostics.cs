using System.Net;
using System.Net.NetworkInformation;
using System.Net.Sockets;
using XivFaceCap.Core.Model;
using XivFaceCap.Core.Providers;

namespace XivFaceCap.Plugin.UI;

/// <summary>
/// Represents an active local IPv4 address discovered for connection diagnostics.
/// </summary>
public sealed record LocalNetworkAddress(string InterfaceName, string IpAddress, bool IsLoopback);

/// <summary>
/// Enumerates active local IPv4 interfaces and provides actionable connection hints per tracking source.
/// </summary>
public sealed class NetworkDiagnostics
{
    private IReadOnlyList<LocalNetworkAddress> _cachedAddresses = [];

    public NetworkDiagnostics()
    {
        Refresh();
    }

    public IReadOnlyList<LocalNetworkAddress> GetLocalIpv4Addresses()
    {
        return _cachedAddresses;
    }

    public void Refresh()
    {
        var results = new List<LocalNetworkAddress>();
        var seenAddresses = new HashSet<string>(StringComparer.Ordinal);

        try
        {
            NetworkInterface[] interfaces = NetworkInterface.GetAllNetworkInterfaces();
            for (int i = 0; i < interfaces.Length; i++)
            {
                NetworkInterface nic = interfaces[i];
                if (nic.OperationalStatus != OperationalStatus.Up)
                {
                    continue;
                }

                IPInterfaceProperties? properties;
                try
                {
                    properties = nic.GetIPProperties();
                }
                catch
                {
                    continue;
                }

                string interfaceName = string.IsNullOrWhiteSpace(nic.Name)
                    ? (string.IsNullOrWhiteSpace(nic.Description) ? "Unknown Interface" : nic.Description)
                    : nic.Name;

                foreach (UnicastIPAddressInformation unicast in properties.UnicastAddresses)
                {
                    IPAddress address = unicast.Address;
                    if (address.AddressFamily != AddressFamily.InterNetwork)
                    {
                        continue;
                    }

                    byte[] bytes = address.GetAddressBytes();
                    if (bytes.Length == 4 && bytes[0] == 169 && bytes[1] == 254)
                    {
                        continue;
                    }

                    string ipText = address.ToString();
                    if (!seenAddresses.Add(ipText))
                    {
                        continue;
                    }

                    bool isLoopback = IPAddress.IsLoopback(address);
                    results.Add(new LocalNetworkAddress(interfaceName, ipText, isLoopback));
                }
            }
        }
        catch
        {
            // Keep an empty snapshot rather than throwing inside UI rendering if network enumeration fails.
            results.Clear();
        }

        results.Sort(CompareAddresses);
        _cachedAddresses = results;
    }

    public string GetConnectionHint(TrackingSourceKind source, TrackingConnectionStatus status, int activePort)
    {
        return source switch
        {
            TrackingSourceKind.VTubeStudioIos => BuildVTubeStudioIosHint(status, activePort),
            TrackingSourceKind.VTubeStudioDesktop => BuildVTubeStudioDesktopHint(status, activePort),
            TrackingSourceKind.BrowserWebcam => BuildBrowserWebcamHint(status, activePort),
            TrackingSourceKind.IFacialMocap => BuildIFacialMocapHint(status, activePort),
            TrackingSourceKind.VmcOsc => BuildVmcOscHint(status, activePort),
            _ => "Select a tracking source above and click Apply & Start.",
        };
    }

    private string? GetPreferredLanIp()
    {
        IReadOnlyList<LocalNetworkAddress> addresses = _cachedAddresses;
        for (int i = 0; i < addresses.Count; i++)
        {
            if (!addresses[i].IsLoopback)
            {
                return addresses[i].IpAddress;
            }
        }

        return null;
    }

    private string BuildVTubeStudioIosHint(TrackingConnectionStatus status, int listenPort)
    {
        string? lanIp = GetPreferredLanIp();
        string pcNote = lanIp is not null ? $" ({lanIp})" : string.Empty;

        return status.State switch
        {
            TrackingConnectionState.Connected =>
                $"Receiving raw 52-blendshape TrueDepth data from VTube Studio iOS on UDP port {listenPort}.",
            TrackingConnectionState.Faulted =>
                $"Could not bind UDP port {listenPort}. Ensure no other app is using it and allow inbound UDP {listenPort} in Windows Firewall.",
            TrackingConnectionState.Stopped =>
                $"In VTube Studio iOS Settings (1st tab, bottom), enable \"3rd Party PC Clients\", enter your iPhone IP above, and click Apply & Start.",
            _ =>
                $"Waiting on UDP {listenPort}{pcNote}. In VTube Studio iOS: Settings -> 3rd Party PC Clients -> ON, verify your iPhone IP matches above, keep iPhone & PC on the same Wi-Fi/LAN, allow inbound UDP {listenPort} in Windows Firewall, and enable iOS Local Network permission.",
        };
    }

    private static string BuildVTubeStudioDesktopHint(TrackingConnectionStatus status, int apiPort)
    {
        return status.State switch
        {
            TrackingConnectionState.Connected =>
                $"Connected to VTube Studio Desktop Public API on port {apiPort}. (Tip: VTS iOS Direct UDP provides all 52 raw ARKit blendshapes instead of summarized parameters.)",
            TrackingConnectionState.Faulted =>
                $"Could not connect to VTube Studio Desktop API on port {apiPort}. Verify Host/Port and try Apply & Restart.",
            TrackingConnectionState.Stopped =>
                $"In VTube Studio Desktop Settings (gear tab), enable \"Start API\" on port {apiPort}, then click Apply & Start and click Allow on the popup inside VTS.",
            _ =>
                $"In VTube Studio Desktop: Settings -> Start API (port {apiPort}). On first connect, click \"Allow\" on the popup inside VTube Studio so XivFaceCap can save its token.",
        };
    }

    private static string BuildBrowserWebcamHint(TrackingConnectionStatus status, int activePort)
    {
        string url = $"http://127.0.0.1:{activePort}/";
        return status.State switch
        {
            TrackingConnectionState.Connected =>
                $"MediaPipe webcam tracker connected via loopback ({url}). Runs locally in your browser at native 60 FPS with camera preview OFF by default.",
            TrackingConnectionState.Faulted =>
                $"Could not bind loopback address {url}. Check whether another app is using port {activePort} or choose a different local port.",
            TrackingConnectionState.Stopped =>
                $"Click Apply & Restart Server, then open {url}. Binds strictly to loopback (127.0.0.1) with camera preview OFF by default.",
            _ =>
                $"Waiting for webcam tracker at {url}. Click \"Open Webcam Tracker in Browser\", allow camera access, and click Start Tracking. (Use Pop Out Window if tracking while fullscreen; preview defaults to OFF.)",
        };
    }

    private string BuildIFacialMocapHint(TrackingConnectionStatus status, int activePort)
    {
        string? lanIp = GetPreferredLanIp();
        string targetHint = lanIp is not null
            ? $"PC LAN IP {lanIp}, UDP port {activePort}"
            : $"your PC's LAN IPv4 above, UDP port {activePort}";

        return status.State switch
        {
            TrackingConnectionState.Connected =>
                $"Receiving iFacialMocap packets on UDP port {activePort}. Keep your phone and PC on the same local network.",
            TrackingConnectionState.Faulted =>
                $"Failed to open UDP port {activePort}. Ensure no other app is bound to it, and allow inbound UDP {activePort} in Windows Firewall.",
            TrackingConnectionState.Stopped =>
                $"Point iFacialMocap to {targetHint}, then click Apply & Start. Allow inbound UDP {activePort} in Windows Firewall and enable Local Network permission on iOS.",
            _ =>
                $"No packets yet — set iFacialMocap's destination to {targetHint}. Check Windows Firewall (allow inbound UDP {activePort}) and iOS Settings > Privacy & Security > Local Network.",
        };
    }

    private string BuildVmcOscHint(TrackingConnectionStatus status, int activePort)
    {
        string? lanIp = GetPreferredLanIp();
        string lanNote = lanIp is not null
            ? $" (or {lanIp}:{activePort} from another device)"
            : string.Empty;

        return status.State switch
        {
            TrackingConnectionState.Connected =>
                $"Receiving VMC OSC packets on UDP port {activePort}.",
            TrackingConnectionState.Faulted =>
                $"Failed to bind UDP port {activePort}. Check for port conflicts and ensure Windows Firewall allows inbound UDP {activePort}.",
            TrackingConnectionState.Stopped =>
                $"Send VMC OSC to 127.0.0.1:{activePort}{lanNote}, then click Apply & Start. Allow inbound UDP {activePort} in Windows Firewall for LAN senders.",
            _ =>
                $"Waiting for VMC OSC on UDP port {activePort}. Send to 127.0.0.1:{activePort}{lanNote} and check Windows Firewall if sending from another PC or phone.",
        };
    }

    private static int CompareAddresses(LocalNetworkAddress left, LocalNetworkAddress right)
    {
        int loopbackCompare = left.IsLoopback.CompareTo(right.IsLoopback);
        if (loopbackCompare != 0)
        {
            return loopbackCompare;
        }

        int nameCompare = string.Compare(left.InterfaceName, right.InterfaceName, StringComparison.OrdinalIgnoreCase);
        if (nameCompare != 0)
        {
            return nameCompare;
        }

        return string.Compare(left.IpAddress, right.IpAddress, StringComparison.Ordinal);
    }
}
