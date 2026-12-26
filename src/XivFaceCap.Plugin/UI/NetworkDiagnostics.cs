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
            TrackingSourceKind.NativeWebcam => BuildNativeWebcamHint(status),
            TrackingSourceKind.IFacialMocap => BuildIFacialMocapHint(status, activePort),
            TrackingSourceKind.VmcOsc => BuildVmcOscHint(status, activePort),
            _ => "Select a tracking source above and click Start.",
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

    private static string BuildNativeWebcamHint(TrackingConnectionStatus status)
    {
        return status.State switch
        {
            TrackingConnectionState.Connected =>
                "Capturing natively in-process via Windows MediaFoundation + ONNX Runtime (CPU/AVX2). Uncheck Auto Exposure in dim rooms to lock 60 FPS.",
            TrackingConnectionState.Faulted =>
                "Native webcam failed to start. Check Windows Camera Privacy permissions, verify no other app has exclusive camera lock, and ensure ONNX models finished downloading.",
            TrackingConnectionState.Stopped =>
                "Select your webcam and a 60 FPS MJPG mode above, then click Start Tracker. Runs 100% locally in-process with preview OFF by default.",
            _ =>
                "Initializing native MediaFoundation camera and ONNX face models...",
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
                $"Point iFacialMocap to {targetHint}, then click Start Tracker. Allow inbound UDP {activePort} in Windows Firewall and enable Local Network permission on iOS.",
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
                $"Send VMC OSC to 127.0.0.1:{activePort}{lanNote}, then click Start Tracker. Allow inbound UDP {activePort} in Windows Firewall for LAN senders.",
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
