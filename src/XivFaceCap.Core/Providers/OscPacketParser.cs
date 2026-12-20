using System.Buffers.Binary;
using System.Text;

namespace XivFaceCap.Core.Providers;

/// <summary>
/// Supported OSC 1.0 argument value types.
/// </summary>
public enum OscArgumentKind
{
    Int32 = 0,
    Float32 = 1,
    String = 2,
    Blob = 3,
    True = 4,
    False = 5,
    Nil = 6,
    Impulse = 7,
}

/// <summary>
/// Single decoded OSC 1.0 message argument.
/// </summary>
public readonly record struct OscArgument(
    OscArgumentKind Kind,
    int IntValue = 0,
    float FloatValue = 0f,
    string? StringValue = null,
    byte[]? BlobValue = null);

/// <summary>
/// Decoded OSC 1.0 message containing an address pattern and ordered arguments.
/// </summary>
public sealed record OscMessage(string Address, IReadOnlyList<OscArgument> Arguments);

/// <summary>
/// Zero-dependency OSC 1.0 binary packet and recursive bundle parser.
/// </summary>
public static class OscPacketParser
{
    public const int MaxPacketBytes = 65536;
    public const int MaxBundleDepth = 8;

    private static ReadOnlySpan<byte> BundlePrefix => "#bundle\0"u8;

    public static bool TryParsePacket(ReadOnlySpan<byte> data, List<OscMessage> output)
    {
        ArgumentNullException.ThrowIfNull(output);

        if (data.IsEmpty || data.Length > MaxPacketBytes || (data.Length & 3) != 0)
        {
            return false;
        }

        int initialCount = output.Count;
        if (!TryParseElement(data, depth: 0, output))
        {
            if (output.Count > initialCount)
            {
                output.RemoveRange(initialCount, output.Count - initialCount);
            }

            return false;
        }

        return true;
    }

    private static bool TryParseElement(ReadOnlySpan<byte> data, int depth, List<OscMessage> output)
    {
        if (data.IsEmpty || (data.Length & 3) != 0)
        {
            return false;
        }

        if (data.StartsWith(BundlePrefix))
        {
            return TryParseBundle(data, depth, output);
        }

        return TryParseMessage(data, output);
    }

    private static bool TryParseBundle(ReadOnlySpan<byte> data, int depth, List<OscMessage> output)
    {
        if (depth >= MaxBundleDepth || data.Length < 16)
        {
            return false;
        }

        // Skip 8-byte "#bundle\0" header and 8-byte OSC timetag.
        int offset = 16;
        while (offset < data.Length)
        {
            if (data.Length - offset < 4)
            {
                return false;
            }

            int elementSize = BinaryPrimitives.ReadInt32BigEndian(data.Slice(offset, 4));
            offset += 4;
            if (elementSize <= 0 || elementSize > data.Length - offset || (elementSize & 3) != 0)
            {
                return false;
            }

            if (!TryParseElement(data.Slice(offset, elementSize), depth + 1, output))
            {
                return false;
            }

            offset += elementSize;
        }

        return true;
    }

    private static bool TryParseMessage(ReadOnlySpan<byte> data, List<OscMessage> output)
    {
        int offset = 0;
        if (!TryReadPaddedString(data, ref offset, out string address) ||
            address.Length == 0 ||
            address[0] != '/')
        {
            return false;
        }

        if (!TryReadPaddedString(data, ref offset, out string typeTags) ||
            typeTags.Length == 0 ||
            typeTags[0] != ',')
        {
            return false;
        }

        int argumentCount = typeTags.Length - 1;
        OscArgument[] arguments = argumentCount > 0 ? new OscArgument[argumentCount] : [];

        for (int i = 0; i < argumentCount; i++)
        {
            switch (typeTags[i + 1])
            {
                case 'i':
                    if (data.Length - offset < 4)
                    {
                        return false;
                    }

                    arguments[i] = new OscArgument(
                        OscArgumentKind.Int32,
                        IntValue: BinaryPrimitives.ReadInt32BigEndian(data.Slice(offset, 4)));
                    offset += 4;
                    break;

                case 'f':
                    if (data.Length - offset < 4)
                    {
                        return false;
                    }

                    arguments[i] = new OscArgument(
                        OscArgumentKind.Float32,
                        FloatValue: BinaryPrimitives.ReadSingleBigEndian(data.Slice(offset, 4)));
                    offset += 4;
                    break;

                case 's':
                    if (!TryReadPaddedString(data, ref offset, out string stringValue))
                    {
                        return false;
                    }

                    arguments[i] = new OscArgument(OscArgumentKind.String, StringValue: stringValue);
                    break;

                case 'b':
                    if (data.Length - offset < 4)
                    {
                        return false;
                    }

                    int blobLength = BinaryPrimitives.ReadInt32BigEndian(data.Slice(offset, 4));
                    offset += 4;
                    if (blobLength < 0 || blobLength > data.Length - offset)
                    {
                        return false;
                    }

                    int paddedBlobLength = (blobLength + 3) & ~3;
                    if (paddedBlobLength > data.Length - offset)
                    {
                        return false;
                    }

                    byte[] blobValue = blobLength > 0 ? data.Slice(offset, blobLength).ToArray() : [];
                    arguments[i] = new OscArgument(OscArgumentKind.Blob, BlobValue: blobValue);
                    offset += paddedBlobLength;
                    break;

                case 'T':
                    arguments[i] = new OscArgument(OscArgumentKind.True);
                    break;

                case 'F':
                    arguments[i] = new OscArgument(OscArgumentKind.False);
                    break;

                case 'N':
                    arguments[i] = new OscArgument(OscArgumentKind.Nil);
                    break;

                case 'I':
                    arguments[i] = new OscArgument(OscArgumentKind.Impulse);
                    break;

                default:
                    return false;
            }
        }

        if (offset != data.Length)
        {
            return false;
        }

        output.Add(new OscMessage(address, arguments));
        return true;
    }

    private static bool TryReadPaddedString(ReadOnlySpan<byte> data, ref int offset, out string value)
    {
        value = string.Empty;
        if (offset >= data.Length)
        {
            return false;
        }

        ReadOnlySpan<byte> remaining = data[offset..];
        int nullIndex = remaining.IndexOf((byte)0);
        if (nullIndex < 0)
        {
            return false;
        }

        int paddedLength = (nullIndex + 4) & ~3;
        if (paddedLength > remaining.Length)
        {
            return false;
        }

        value = Encoding.UTF8.GetString(remaining[..nullIndex]);
        offset += paddedLength;
        return true;
    }
}
