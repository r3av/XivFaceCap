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

    private static string BuildBrowserWebcamHint(TrackingConnectionStatus status, int activePort)
    {
        string url = $"http://127.0.0.1:{activePort}/";
        return status.State switch
        {
            TrackingConnectionState.Connected =>
                $"Browser webcam connected via loopback ({url}). Tracking runs locally in your browser; camera preview defaults to OFF for privacy.",
            TrackingConnectionState.Faulted =>
                $"Could not bind loopback address {url}. Check whether another app is using port {activePort} or choose a different port.",
            TrackingConnectionState.Stopped =>
                $"Click Apply & Start, then open {url}. The tracker binds strictly to loopback (127.0.0.1) and keeps camera preview OFF by default.",
            _ =>
                $"Waiting for browser webcam at {url}. Bound strictly to loopback (127.0.0.1) — click Launch Webcam Tracker and allow camera access. Preview defaults to OFF for privacy.",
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
