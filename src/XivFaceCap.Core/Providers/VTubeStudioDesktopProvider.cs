using System.Diagnostics;
using System.Globalization;
using System.Net.WebSockets;
using System.Numerics;
using System.Text;
using System.Text.Json;
using XivFaceCap.Core.Model;

namespace XivFaceCap.Core.Providers;

/// <summary>
/// WebSocket API client for VTube Studio Desktop (<c>ws://127.0.0.1:8001</c>).
/// Authenticates once via token prompt, persists the issued token via callback, and polls <c>InputParameterListRequest</c>.
/// </summary>
public sealed class VTubeStudioDesktopProvider : IFaceTrackingSource
{
    public const string DefaultHost = "127.0.0.1";
    public const int DefaultPort = 8001;
    public const string DefaultPluginName = "XivFaceCap";
    public const string DefaultPluginDeveloper = "r3av";
    public const int DefaultPollIntervalMs = 33;
    public const int MaxMessageBytes = 262144;

    private const string ApiName = "VTubeStudioPublicAPI";
    private const string ApiVersion = "1.0";
    private const float DegreesToRadians = MathF.PI / 180f;
    private const float EyeYawScaleDegrees = 20f;
    private const float EyePitchScaleDegrees = 15f;
    private const int ReceiveChunkBytes = 8192;
    private static readonly int[] ReconnectBackoffMs = [1000, 2000, 4000, 5000];
    private static readonly TimeSpan AuthRequestTimeout = TimeSpan.FromSeconds(10);
    private static readonly TimeSpan TokenApprovalTimeout = TimeSpan.FromSeconds(60);
    private static readonly TimeSpan DeniedRetryDelay = TimeSpan.FromSeconds(10);
    private static readonly TimeSpan PollResponseTimeout = TimeSpan.FromSeconds(5);
    private static readonly long ConnectedTimeoutTicks = 2 * TimeSpan.TicksPerSecond;

    private readonly string _host;
    private readonly int _port;
    private readonly Action<string>? _onAuthTokenIssued;
    private readonly int _pollIntervalMs;
    private readonly Lock _stateLock = new();

    private string _authToken;
    private CancellationTokenSource? _cts;
    private Task? _workerTask;
    private int _requestCounter;
    private bool _isRunning;
    private bool _isFaulted;
    private bool _isDisposed;
    private string _statusMessage = "Stopped.";

    public VTubeStudioDesktopProvider(
        string host = DefaultHost,
        int port = DefaultPort,
        string? savedAuthToken = null,
        Action<string>? onAuthTokenIssued = null,
        int pollIntervalMs = DefaultPollIntervalMs)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(port, 1);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(port, 65535);

        string trimmedHost = host?.Trim() ?? string.Empty;
        _host = trimmedHost.Length == 0 ? DefaultHost : trimmedHost;
        _port = port;
        _authToken = savedAuthToken?.Trim() ?? string.Empty;
        _onAuthTokenIssued = onAuthTokenIssued;
        _pollIntervalMs = Math.Clamp(pollIntervalMs, 16, 500);
    }

    public TrackingSourceKind SourceKind => TrackingSourceKind.VTubeStudioDesktop;

    public FrameMailbox Mailbox { get; } = new();

    public TrackingConnectionStatus GetStatus(long nowUtcTicks)
    {
        bool isFaulted;
        bool isRunning;
        string statusMessage;

        lock (_stateLock)
        {
            isFaulted = _isFaulted;
            isRunning = _isRunning;
            statusMessage = _statusMessage;
        }

        long lastPacket = Mailbox.LastPacketUtcTicks;
        double fps = Mailbox.EstimatedFps;

        if (isFaulted)
        {
            return new TrackingConnectionStatus(TrackingConnectionState.Faulted, statusMessage, 0.0, lastPacket);
        }

        if (!isRunning)
        {
            return new TrackingConnectionStatus(TrackingConnectionState.Stopped, statusMessage, 0.0, lastPacket);
        }

        if (IsRecentPacket(lastPacket, nowUtcTicks))
        {
            var connectedMessage = string.Create(
                CultureInfo.InvariantCulture,
                $"Connected to VTS Desktop ws://{_host}:{_port} ({fps:0.0} fps).");
            return new TrackingConnectionStatus(TrackingConnectionState.Connected, connectedMessage, fps, lastPacket);
        }

        return new TrackingConnectionStatus(TrackingConnectionState.Listening, statusMessage, fps, lastPacket);
    }

    public Task StartAsync(CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();

        lock (_stateLock)
        {
            ObjectDisposedException.ThrowIf(_isDisposed, this);
            if (_isRunning)
            {
                return Task.CompletedTask;
            }

            _isFaulted = false;
            var cts = new CancellationTokenSource();
            _cts = cts;
            _isRunning = true;
            _statusMessage = $"Connecting to VTube Studio Desktop at ws://{_host}:{_port}...";
            _workerTask = Task.Run(() => RunLoopAsync(cts.Token), CancellationToken.None);
        }

        return Task.CompletedTask;
    }

    public Task StopAsync(CancellationToken cancellationToken = default)
    {
        return StopInternalAsync();
    }

    public async ValueTask DisposeAsync()
    {
        lock (_stateLock)
        {
            if (_isDisposed)
            {
                return;
            }

            _isDisposed = true;
        }

        await StopInternalAsync().ConfigureAwait(false);
    }

    public static bool TryParseInputParameterListResponse(
        string? json,
        long timestampUtcTicks,
        out FaceTrackingFrame? frame)
    {
        frame = null;
        if (string.IsNullOrWhiteSpace(json) || json.Length > MaxMessageBytes)
        {
            return false;
        }

        try
        {
            using JsonDocument doc = JsonDocument.Parse(json);
            JsonElement root = doc.RootElement;
            if (root.ValueKind != JsonValueKind.Object)
            {
                return false;
            }

            if (!TryGetStringProperty(root, "messageType", out string? messageType)
                || !string.Equals(messageType, "InputParameterListResponse", StringComparison.Ordinal))
            {
                return false;
            }

            if (!root.TryGetProperty("data", out JsonElement dataElem) || dataElem.ValueKind != JsonValueKind.Object)
            {
                return false;
            }

            float[] weights = new float[BlendShapeNames.Count];
            bool parsedAny = false;
            float faceAngleX = 0f;
            float faceAngleY = 0f;
            float faceAngleZ = 0f;
            float eyeLeftX = 0f;
            float eyeLeftY = 0f;
            float eyeRightX = 0f;
            float eyeRightY = 0f;
            bool hasBrowLeftY = false;
            bool hasBrowRightY = false;
            float browLeftUp = 0f;
            float browRightUp = 0f;
            bool hasBrows = false;
            float browsUp = 0f;
            float browsDown = 0f;

            if (dataElem.TryGetProperty("defaultParameters", out JsonElement defaultParams)
                && defaultParams.ValueKind == JsonValueKind.Array)
            {
                foreach (JsonElement param in defaultParams.EnumerateArray())
                {
                    if (!TryReadParameter(param, out string name, out float value, out float min, out float max, out float defaultValue))
                    {
                        continue;
                    }

                    switch (name)
                    {
                        case "FaceAngleX":
                            faceAngleX = value;
                            parsedAny = true;
                            break;
                        case "FaceAngleY":
                            faceAngleY = value;
                            parsedAny = true;
                            break;
                        case "FaceAngleZ":
                            faceAngleZ = value;
                            parsedAny = true;
                            break;
                        case "MouthOpen":
                            weights[(int)BlendShapeId.JawOpen] = Math.Clamp(value, 0f, 1f);
                            parsedAny = true;
                            break;
                        case "MouthSmile":
                            ApplyMouthSmile(weights, value, min, max, defaultValue);
                            parsedAny = true;
                            break;
                        case "MouthX":
                            ApplyMouthX(weights, value, min, max);
                            parsedAny = true;
                            break;
                        case "EyeOpenLeft":
                            ApplyEyeOpen(weights, BlendShapeId.EyeBlinkLeft, BlendShapeId.EyeWideLeft, value);
                            parsedAny = true;
                            break;
                        case "EyeOpenRight":
                            ApplyEyeOpen(weights, BlendShapeId.EyeBlinkRight, BlendShapeId.EyeWideRight, value);
                            parsedAny = true;
                            break;
                        case "EyeLeftX":
                            eyeLeftX = value;
                            parsedAny = true;
                            break;
                        case "EyeLeftY":
                            eyeLeftY = value;
                            parsedAny = true;
                            break;
                        case "EyeRightX":
                            eyeRightX = value;
                            parsedAny = true;
                            break;
                        case "EyeRightY":
                            eyeRightY = value;
                            parsedAny = true;
                            break;
                        case "BrowLeftY":
                            (float upL, float downL) = SplitSignedAroundDefault(value, min, max, defaultValue);
                            browLeftUp = upL;
                            weights[(int)BlendShapeId.BrowOuterUpLeft] = upL;
                            weights[(int)BlendShapeId.BrowDownLeft] = downL;
                            hasBrowLeftY = true;
                            parsedAny = true;
                            break;
                        case "BrowRightY":
                            (float upR, float downR) = SplitSignedAroundDefault(value, min, max, defaultValue);
                            browRightUp = upR;
                            weights[(int)BlendShapeId.BrowOuterUpRight] = upR;
                            weights[(int)BlendShapeId.BrowDownRight] = downR;
                            hasBrowRightY = true;
                            parsedAny = true;
                            break;
                        case "Brows":
                            (browsUp, browsDown) = SplitSignedAroundDefault(value, min, max, defaultValue);
                            hasBrows = true;
                            parsedAny = true;
                            break;
                        case "CheekPuff":
                            weights[(int)BlendShapeId.CheekPuff] = Math.Clamp(value, 0f, 1f);
                            parsedAny = true;
                            break;
                        case "TongueOut":
                            weights[(int)BlendShapeId.TongueOut] = Math.Clamp(value, 0f, 1f);
                            parsedAny = true;
                            break;
                    }
                }
            }

            if (hasBrowLeftY || hasBrowRightY)
            {
                float innerUp = hasBrowLeftY && hasBrowRightY
                    ? 0.5f * (browLeftUp + browRightUp)
                    : (hasBrowLeftY ? browLeftUp : browRightUp);
                weights[(int)BlendShapeId.BrowInnerUp] = Math.Clamp(innerUp, 0f, 1f);
            }
            else if (hasBrows)
            {
                weights[(int)BlendShapeId.BrowInnerUp] = browsUp;
                weights[(int)BlendShapeId.BrowOuterUpLeft] = browsUp;
                weights[(int)BlendShapeId.BrowOuterUpRight] = browsUp;
                weights[(int)BlendShapeId.BrowDownLeft] = browsDown;
                weights[(int)BlendShapeId.BrowDownRight] = browsDown;
            }

            // Override with higher-fidelity custom ARKit parameters if exposed (e.g., VBridger).
            if (dataElem.TryGetProperty("customParameters", out JsonElement customParams)
                && customParams.ValueKind == JsonValueKind.Array)
            {
                foreach (JsonElement param in customParams.EnumerateArray())
                {
                    if (!TryReadParameter(param, out string name, out float value, out _, out _, out _)
                        || !BlendShapeNames.TryParseIgnoreCase(name, out BlendShapeId id))
                    {
                        continue;
                    }

                    weights[(int)id] = Math.Clamp(value, 0f, 1f);
                    parsedAny = true;
                }
            }

            if (!parsedAny)
            {
                return false;
            }

            // VTS Desktop Live2D defaults: +FaceAngleX = turn right, +FaceAngleY = look up, +FaceAngleZ = lean left.
            // Convert to canonical unmirrored right-handed frame (+yaw = user left, +pitch = chin down, +roll = user right).
            float yawRad = -faceAngleX * DegreesToRadians;
            float pitchRad = -faceAngleY * DegreesToRadians;
            float rollRad = -faceAngleZ * DegreesToRadians;
            Quaternion headRotation = Quaternion.CreateFromYawPitchRoll(yawRad, pitchRad, rollRad);

            Quaternion leftEyeRotation = Quaternion.CreateFromYawPitchRoll(
                -Math.Clamp(eyeLeftX, -1f, 1f) * EyeYawScaleDegrees * DegreesToRadians,
                -Math.Clamp(eyeLeftY, -1f, 1f) * EyePitchScaleDegrees * DegreesToRadians,
                0f);
            Quaternion rightEyeRotation = Quaternion.CreateFromYawPitchRoll(
                -Math.Clamp(eyeRightX, -1f, 1f) * EyeYawScaleDegrees * DegreesToRadians,
                -Math.Clamp(eyeRightY, -1f, 1f) * EyePitchScaleDegrees * DegreesToRadians,
                0f);

            frame = FaceTrackingFrame.Create(
                weights,
                headRotation,
                leftEyeRotation,
                rightEyeRotation,
                timestampUtcTicks,
                TrackingSourceKind.VTubeStudioDesktop);
            return true;
        }
        catch (JsonException)
        {
            frame = null;
            return false;
        }
    }

    private async Task StopInternalAsync()
    {
        CancellationTokenSource? cts;
        Task? workerTask;

        lock (_stateLock)
        {
            cts = _cts;
            workerTask = _workerTask;
            _cts = null;
            _workerTask = null;
            _isRunning = false;
            _isFaulted = false;
            _statusMessage = "Stopped.";
        }

        if (cts is not null)
        {
            await cts.CancelAsync().ConfigureAwait(false);
        }

        if (workerTask is not null)
        {
            try
            {
                await workerTask.ConfigureAwait(false);
            }
            catch (OperationCanceledException)
            {
                // Expected on shutdown.
            }
        }

        cts?.Dispose();
    }

    private async Task RunLoopAsync(CancellationToken cancellationToken)
    {
        string formattedHost = _host.Contains(':', StringComparison.Ordinal) && !_host.StartsWith('[')
            ? $"[{_host}]"
            : _host;

        if (!Uri.TryCreate($"ws://{formattedHost}:{_port}", UriKind.Absolute, out Uri? endpointUri))
        {
            SetFaulted($"Invalid VTube Studio Desktop WebSocket endpoint: ws://{_host}:{_port}");
            return;
        }

        int attempt = 0;
        while (!cancellationToken.IsCancellationRequested)
        {
            using var ws = new ClientWebSocket();
            try
            {
                SetStatus($"Connecting to VTube Studio Desktop at {endpointUri}...");
                await ws.ConnectAsync(endpointUri, cancellationToken).ConfigureAwait(false);
                attempt = 0;

                bool authenticated = await AuthenticateAsync(ws, cancellationToken).ConfigureAwait(false);
                if (!authenticated)
                {
                    await Task.Delay(DeniedRetryDelay, cancellationToken).ConfigureAwait(false);
                    continue;
                }

                SetStatus($"Authenticated with VTube Studio Desktop ({endpointUri}). Waiting for parameters...");
                await PollParametersLoopAsync(ws, cancellationToken).ConfigureAwait(false);
            }
            catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
            {
                break;
            }
            catch (WebSocketException ex)
            {
                SetStatus($"Waiting for VTube Studio Desktop at {endpointUri} ({ex.Message}). Enable Start API in VTS settings.");
            }
            catch (Exception ex)
            {
                SetStatus($"VTube Studio Desktop connection error: {ex.Message}");
            }

            if (cancellationToken.IsCancellationRequested)
            {
                break;
            }

            int delayMs = ReconnectBackoffMs[Math.Min(attempt, ReconnectBackoffMs.Length - 1)];
            attempt++;
            try
            {
                await Task.Delay(delayMs, cancellationToken).ConfigureAwait(false);
            }
            catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
            {
                break;
            }
        }
    }

    private async Task<bool> AuthenticateAsync(ClientWebSocket ws, CancellationToken cancellationToken)
    {
        if (!string.IsNullOrEmpty(_authToken))
        {
            string? authResponse = await SendAndReceiveAsync(
                ws,
                BuildAuthenticationRequest(_authToken),
                AuthRequestTimeout,
                cancellationToken).ConfigureAwait(false);
            if (authResponse is not null && IsAuthenticatedResponse(authResponse))
            {
                return true;
            }

            _authToken = string.Empty;
        }

        SetStatus("Waiting for Allow click in VTube Studio Desktop...");
        string? tokenResponse = await SendAndReceiveAsync(
            ws,
            BuildAuthenticationTokenRequest(),
            TokenApprovalTimeout,
            cancellationToken).ConfigureAwait(false);
        if (tokenResponse is null)
        {
            SetStatus("Timed out waiting for VTube Studio Desktop token approval.");
            return false;
        }

        if (IsApiError(tokenResponse, out int errorId, out string errorMessage))
        {
            SetStatus(errorId == 50
                ? "Access denied in VTube Studio. Click Apply & Restart to retry."
                : $"VTube Studio API error ({errorId}): {errorMessage}");
            return false;
        }

        if (!TryExtractAuthToken(tokenResponse, out string? issuedToken) || string.IsNullOrEmpty(issuedToken))
        {
            SetStatus("VTube Studio Desktop returned an invalid authentication token.");
            return false;
        }

        _authToken = issuedToken;
        try
        {
            _onAuthTokenIssued?.Invoke(issuedToken);
        }
        catch
        {
            // Token persistence errors should not tear down the active session.
        }

        string? sessionResponse = await SendAndReceiveAsync(
            ws,
            BuildAuthenticationRequest(issuedToken),
            AuthRequestTimeout,
            cancellationToken).ConfigureAwait(false);
        if (sessionResponse is not null && IsAuthenticatedResponse(sessionResponse))
        {
            return true;
        }

        SetStatus("VTube Studio Desktop rejected the issued authentication token.");
        return false;
    }

    private async Task PollParametersLoopAsync(ClientWebSocket ws, CancellationToken cancellationToken)
    {
        var stopwatch = new Stopwatch();
        while (!cancellationToken.IsCancellationRequested && ws.State == WebSocketState.Open)
        {
            stopwatch.Restart();

            string? response = await SendAndReceiveAsync(
                ws,
                BuildInputParameterListRequest(),
                PollResponseTimeout,
                cancellationToken).ConfigureAwait(false);
            if (response is null)
            {
                return;
            }

            if (IsApiError(response, out int errorId, out string errorMessage))
            {
                SetStatus(errorId is 8 or 50
                    ? "VTube Studio Desktop session is not authenticated; re-authenticating..."
                    : $"VTube Studio API error ({errorId}): {errorMessage}");
                return;
            }

            if (TryParseInputParameterListResponse(response, DateTime.UtcNow.Ticks, out FaceTrackingFrame? frame)
                && frame is not null)
            {
                Mailbox.Publish(frame);
            }

            int remainingMs = _pollIntervalMs - (int)stopwatch.ElapsedMilliseconds;
            if (remainingMs > 0)
            {
                await Task.Delay(remainingMs, cancellationToken).ConfigureAwait(false);
            }
        }
    }

    private async Task<string?> SendAndReceiveAsync(
        ClientWebSocket ws,
        string payloadJson,
        TimeSpan timeout,
        CancellationToken cancellationToken)
    {
        using var timeoutCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        timeoutCts.CancelAfter(timeout);

        byte[] payloadBytes = Encoding.UTF8.GetBytes(payloadJson);
        try
        {
            await ws.SendAsync(payloadBytes.AsMemory(), WebSocketMessageType.Text, endOfMessage: true, timeoutCts.Token)
                .ConfigureAwait(false);
            return await ReceiveTextMessageAsync(ws, timeoutCts.Token).ConfigureAwait(false);
        }
        catch (OperationCanceledException) when (!cancellationToken.IsCancellationRequested)
        {
            return null;
        }
    }

    private static async Task<string?> ReceiveTextMessageAsync(ClientWebSocket ws, CancellationToken cancellationToken)
    {
        var buffer = new byte[ReceiveChunkBytes];
        using var stream = new MemoryStream();

        while (true)
        {
            ValueWebSocketReceiveResult result = await ws.ReceiveAsync(buffer.AsMemory(), cancellationToken).ConfigureAwait(false);
            if (result.MessageType == WebSocketMessageType.Close)
            {
                return null;
            }

            if (stream.Length + result.Count > MaxMessageBytes)
            {
                return null;
            }

            if (result.Count > 0)
            {
                stream.Write(buffer, 0, result.Count);
            }

            if (result.EndOfMessage)
            {
                return result.MessageType == WebSocketMessageType.Text
                    ? Encoding.UTF8.GetString(stream.ToArray())
                    : null;
            }
        }
    }

    private string NextRequestId()
    {
        int id = Interlocked.Increment(ref _requestCounter);
        return string.Create(CultureInfo.InvariantCulture, $"xfc_{id}");
    }

    private string BuildAuthenticationTokenRequest()
    {
        using var stream = new MemoryStream();
        using (var writer = new Utf8JsonWriter(stream))
        {
            writer.WriteStartObject();
            writer.WriteString("apiName", ApiName);
            writer.WriteString("apiVersion", ApiVersion);
            writer.WriteString("requestID", NextRequestId());
            writer.WriteString("messageType", "AuthenticationTokenRequest");
            writer.WriteStartObject("data");
            writer.WriteString("pluginName", DefaultPluginName);
            writer.WriteString("pluginDeveloper", DefaultPluginDeveloper);
            writer.WriteEndObject();
            writer.WriteEndObject();
        }

        return Encoding.UTF8.GetString(stream.ToArray());
    }

    private string BuildAuthenticationRequest(string token)
    {
        using var stream = new MemoryStream();
        using (var writer = new Utf8JsonWriter(stream))
        {
            writer.WriteStartObject();
            writer.WriteString("apiName", ApiName);
            writer.WriteString("apiVersion", ApiVersion);
            writer.WriteString("requestID", NextRequestId());
            writer.WriteString("messageType", "AuthenticationRequest");
            writer.WriteStartObject("data");
            writer.WriteString("pluginName", DefaultPluginName);
            writer.WriteString("pluginDeveloper", DefaultPluginDeveloper);
            writer.WriteString("authenticationToken", token);
            writer.WriteEndObject();
            writer.WriteEndObject();
        }

        return Encoding.UTF8.GetString(stream.ToArray());
    }

    private string BuildInputParameterListRequest()
    {
        using var stream = new MemoryStream();
        using (var writer = new Utf8JsonWriter(stream))
        {
            writer.WriteStartObject();
            writer.WriteString("apiName", ApiName);
            writer.WriteString("apiVersion", ApiVersion);
            writer.WriteString("requestID", NextRequestId());
            writer.WriteString("messageType", "InputParameterListRequest");
            writer.WriteEndObject();
        }

        return Encoding.UTF8.GetString(stream.ToArray());
    }

    private void SetStatus(string message)
    {
        lock (_stateLock)
        {
            if (_isRunning)
            {
                _statusMessage = message;
            }
        }
    }

    private void SetFaulted(string message)
    {
        lock (_stateLock)
        {
            _isRunning = false;
            _isFaulted = true;
            _statusMessage = message;
        }
    }

    private static void ApplyMouthSmile(float[] weights, float value, float min, float max, float defaultValue)
    {
        float neutral = defaultValue > 0.1f && defaultValue < 0.9f ? defaultValue : 0.5f;
        float upRange = MathF.Max(1e-4f, max - neutral);
        float downRange = MathF.Max(1e-4f, neutral - min);
        if (value >= neutral)
        {
            float smile = Math.Clamp((value - neutral) / upRange, 0f, 1f);
            weights[(int)BlendShapeId.MouthSmileLeft] = smile;
            weights[(int)BlendShapeId.MouthSmileRight] = smile;
        }
        else
        {
            float frown = Math.Clamp((neutral - value) / downRange, 0f, 1f);
            weights[(int)BlendShapeId.MouthFrownLeft] = frown;
            weights[(int)BlendShapeId.MouthFrownRight] = frown;
        }
    }

    private static void ApplyMouthX(float[] weights, float value, float min, float max)
    {
        if (value > 0f)
        {
            float range = max > 0f ? max : 1f;
            weights[(int)BlendShapeId.MouthRight] = Math.Clamp(value / range, 0f, 1f);
        }
        else if (value < 0f)
        {
            float range = min < 0f ? -min : 1f;
            weights[(int)BlendShapeId.MouthLeft] = Math.Clamp(-value / range, 0f, 1f);
        }
    }

    private static void ApplyEyeOpen(float[] weights, BlendShapeId blinkShape, BlendShapeId wideShape, float value)
    {
        weights[(int)blinkShape] = Math.Clamp(1f - value, 0f, 1f);
        if (value > 1f)
        {
            weights[(int)wideShape] = Math.Clamp(value - 1f, 0f, 1f);
        }
    }

    private static (float Up, float Down) SplitSignedAroundDefault(float value, float min, float max, float defaultValue)
    {
        float neutral = defaultValue >= min && defaultValue <= max ? defaultValue : 0.5f * (min + max);
        if (value >= neutral)
        {
            float upRange = MathF.Max(1e-4f, max - neutral);
            return (Math.Clamp((value - neutral) / upRange, 0f, 1f), 0f);
        }

        float downRange = MathF.Max(1e-4f, neutral - min);
        return (0f, Math.Clamp((neutral - value) / downRange, 0f, 1f));
    }

    private static bool TryReadParameter(
        JsonElement elem,
        out string name,
        out float value,
        out float min,
        out float max,
        out float defaultValue)
    {
        name = string.Empty;
        value = 0f;
        min = 0f;
        max = 1f;
        defaultValue = 0f;

        if (elem.ValueKind != JsonValueKind.Object)
        {
            return false;
        }

        if (!TryGetStringProperty(elem, "name", out string? parsedName) || string.IsNullOrEmpty(parsedName))
        {
            return false;
        }

        if (!TryGetFloatProperty(elem, "value", out value))
        {
            return false;
        }

        name = parsedName;
        if (!TryGetFloatProperty(elem, "min", out min))
        {
            min = 0f;
        }

        if (!TryGetFloatProperty(elem, "max", out max))
        {
            max = 1f;
        }

        if (!TryGetFloatProperty(elem, "defaultValue", out defaultValue))
        {
            defaultValue = 0f;
        }

        return true;
    }

    private static bool IsAuthenticatedResponse(string json)
    {
        try
        {
            using JsonDocument doc = JsonDocument.Parse(json);
            JsonElement root = doc.RootElement;
            if (!TryGetStringProperty(root, "messageType", out string? msgType)
                || !string.Equals(msgType, "AuthenticationResponse", StringComparison.Ordinal))
            {
                return false;
            }

            return root.TryGetProperty("data", out JsonElement data)
                && data.ValueKind == JsonValueKind.Object
                && data.TryGetProperty("authenticated", out JsonElement authProp)
                && authProp.ValueKind == JsonValueKind.True;
        }
        catch (JsonException)
        {
            return false;
        }
    }

    private static bool TryExtractAuthToken(string json, out string? token)
    {
        token = null;
        try
        {
            using JsonDocument doc = JsonDocument.Parse(json);
            JsonElement root = doc.RootElement;
            if (!TryGetStringProperty(root, "messageType", out string? msgType)
                || !string.Equals(msgType, "AuthenticationTokenResponse", StringComparison.Ordinal))
            {
                return false;
            }

            if (root.TryGetProperty("data", out JsonElement data)
                && data.ValueKind == JsonValueKind.Object
                && TryGetStringProperty(data, "authenticationToken", out token))
            {
                return true;
            }

            return false;
        }
        catch (JsonException)
        {
            token = null;
            return false;
        }
    }

    private static bool IsApiError(string json, out int errorId, out string message)
    {
        errorId = 0;
        message = string.Empty;
        try
        {
            using JsonDocument doc = JsonDocument.Parse(json);
            JsonElement root = doc.RootElement;
            if (!TryGetStringProperty(root, "messageType", out string? msgType)
                || !string.Equals(msgType, "APIError", StringComparison.Ordinal))
            {
                return false;
            }

            if (root.TryGetProperty("data", out JsonElement data) && data.ValueKind == JsonValueKind.Object)
            {
                if (data.TryGetProperty("errorID", out JsonElement errIdProp) && errIdProp.ValueKind == JsonValueKind.Number)
                {
                    errIdProp.TryGetInt32(out errorId);
                }

                if (TryGetStringProperty(data, "message", out string? parsedMsg) && parsedMsg is not null)
                {
                    message = parsedMsg;
                }
            }

            return true;
        }
        catch (JsonException)
        {
            return false;
        }
    }

    private static bool TryGetStringProperty(JsonElement obj, string name, out string? value)
    {
        value = null;
        if (!obj.TryGetProperty(name, out JsonElement prop) || prop.ValueKind != JsonValueKind.String)
        {
            return false;
        }

        value = prop.GetString();
        return value is not null;
    }

    private static bool TryGetFloatProperty(JsonElement obj, string name, out float value)
    {
        value = 0f;
        if (!obj.TryGetProperty(name, out JsonElement prop) || prop.ValueKind != JsonValueKind.Number)
        {
            return false;
        }

        if (!prop.TryGetSingle(out float parsed) || !float.IsFinite(parsed))
        {
            return false;
        }

        value = parsed;
        return true;
    }

    private static bool IsRecentPacket(long lastPacketUtcTicks, long nowUtcTicks)
    {
        if (lastPacketUtcTicks <= 0)
        {
            return false;
        }

        return lastPacketUtcTicks <= nowUtcTicks
            ? nowUtcTicks - lastPacketUtcTicks <= ConnectedTimeoutTicks
            : lastPacketUtcTicks - nowUtcTicks <= TimeSpan.TicksPerSecond;
    }
}
