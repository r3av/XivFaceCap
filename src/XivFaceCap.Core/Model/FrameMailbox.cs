namespace XivFaceCap.Core.Model;

/// <summary>
/// Lock-free single-slot mailbox ensuring consumers always read the newest frame without queueing stale data.
/// </summary>
public sealed class FrameMailbox
{
    private const double FpsSmoothingAlpha = 0.2;

    private FaceTrackingFrame? _latestFrame;
    private int _hasUnread;
    private long _lastPacketUtcTicks;
    private long _totalReceivedCount;
    private long _overwrittenCount;
    private long _estimatedFpsBits;

    public long LastPacketUtcTicks => Volatile.Read(ref _lastPacketUtcTicks);

    public long TotalReceivedCount => Volatile.Read(ref _totalReceivedCount);

    public long OverwrittenCount => Volatile.Read(ref _overwrittenCount);

    public double EstimatedFps => BitConverter.Int64BitsToDouble(Volatile.Read(ref _estimatedFpsBits));

    public void Publish(FaceTrackingFrame frame)
    {
        ArgumentNullException.ThrowIfNull(frame);

        var timestamp = frame.TimestampUtcTicks > 0
            ? frame.TimestampUtcTicks
            : DateTime.UtcNow.Ticks;

        Interlocked.Exchange(ref _latestFrame, frame);
        Interlocked.Increment(ref _totalReceivedCount);

        if (Interlocked.Exchange(ref _hasUnread, 1) == 1)
        {
            Interlocked.Increment(ref _overwrittenCount);
        }

        var previousTimestamp = Interlocked.Exchange(ref _lastPacketUtcTicks, timestamp);
        if (previousTimestamp > 0 && timestamp > previousTimestamp)
        {
            var deltaSeconds = (timestamp - previousTimestamp) / (double)TimeSpan.TicksPerSecond;
            if (deltaSeconds > 1e-6 && deltaSeconds < 5.0)
            {
                var instantFps = 1.0 / deltaSeconds;
                var previousFps = BitConverter.Int64BitsToDouble(Volatile.Read(ref _estimatedFpsBits));
                var updatedFps = previousFps <= 0.0
                    ? instantFps
                    : (previousFps * (1.0 - FpsSmoothingAlpha)) + (instantFps * FpsSmoothingAlpha);
                Volatile.Write(ref _estimatedFpsBits, BitConverter.DoubleToInt64Bits(updatedFps));
            }
        }
    }

    public bool TryReadLatest(out FaceTrackingFrame? frame)
    {
        frame = Volatile.Read(ref _latestFrame);
        if (frame is null)
        {
            return false;
        }

        Interlocked.Exchange(ref _hasUnread, 0);
        return true;
    }

    public FaceTrackingFrame ReadLatestOrNeutral()
    {
        return TryReadLatest(out var frame) && frame is not null
            ? frame
            : FaceTrackingFrame.Neutral;
    }

    public void Reset()
    {
        Interlocked.Exchange(ref _latestFrame, null);
        Interlocked.Exchange(ref _hasUnread, 0);
        Interlocked.Exchange(ref _lastPacketUtcTicks, 0L);
        Interlocked.Exchange(ref _totalReceivedCount, 0L);
        Interlocked.Exchange(ref _overwrittenCount, 0L);
        Volatile.Write(ref _estimatedFpsBits, 0L);
    }
}
