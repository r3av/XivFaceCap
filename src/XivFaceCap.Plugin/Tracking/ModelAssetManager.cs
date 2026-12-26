using System.Net.Http;
using System.Security.Cryptography;
using System.Text.Json;

namespace XivFaceCap.Plugin.Tracking;

/// <summary>
/// Descriptor for a required ONNX model asset.
/// </summary>
public sealed record ModelAssetDescriptor(
    string FileName,
    string DownloadUrl,
    long ExpectedBytes,
    string ExpectedSha256);

/// <summary>
/// Resolved local paths to the three verified MediaPipe ONNX models.
/// </summary>
public sealed record ResolvedModelPaths(
    string FaceDetectorPath,
    string FaceLandmarksPath,
    string FaceBlendshapesPath);

/// <summary>
/// Thread-safe progress snapshot for ONNX model downloads and verification.
/// </summary>
public readonly record struct ModelDownloadProgress(
    bool IsDownloading,
    int CompletedFiles,
    int TotalFiles,
    string CurrentFileName,
    long BytesDownloaded,
    long TotalBytes,
    string StatusMessage,
    string? ErrorMessage)
{
    public float Fraction => TotalBytes > 0
        ? Math.Clamp((float)((double)BytesDownloaded / TotalBytes), 0f, 1f)
        : (TotalFiles > 0 ? Math.Clamp((float)CompletedFiles / TotalFiles, 0f, 1f) : 0f);
}

/// <summary>
/// Downloads, caches (<c>&lt;ConfigDir&gt;/models/</c>), and SHA-256 verifies the 3 Apache-2.0
/// MediaPipe Face Landmarker ONNX models asynchronously.
/// </summary>
public sealed class ModelAssetManager : IDisposable
{
    public const string ReleaseBaseUrl = "https://github.com/r3av/XivFaceCap/releases/download/models-v2";
    public const string ManifestUrl = ReleaseBaseUrl + "/models-manifest.json";

    public const string FaceDetectorFileName = "face_detector.onnx";
    public const string FaceLandmarksFileName = "face_landmarks.onnx";
    public const string FaceBlendshapesFileName = "face_blendshapes.onnx";

    /// <summary>
    /// Default pinned model descriptors from the verified <c>models-v2</c> release manifest.
    /// </summary>
    public static IReadOnlyList<ModelAssetDescriptor> DefaultModels { get; } =
    [
        new(
            FaceDetectorFileName,
            $"{ReleaseBaseUrl}/{FaceDetectorFileName}",
            418_487,
            "ab222b8b0110b63bdd97ca64c1da0228aafc6a28869390d927d54c4b7d49da2c"),
        new(
            FaceLandmarksFileName,
            $"{ReleaseBaseUrl}/{FaceLandmarksFileName}",
            4_921_028,
            "f29439be5735547884c3eaa70899a17df4bb19046aa5b343d94f0c6fdd2b14c2"),
        new(
            FaceBlendshapesFileName,
            $"{ReleaseBaseUrl}/{FaceBlendshapesFileName}",
            1_883_907,
            "a739e9d9b41da3dedc5913c3f6cbbf84938caacba08cc8c38019255178f800b1"),
    ];

    private readonly string _modelsDirectory;
    private readonly HttpClient _httpClient;
    private readonly bool _ownsHttpClient;
    private readonly SemaphoreSlim _downloadLock = new(1, 1);
    private readonly object _progressLock = new();

    private ModelDownloadProgress _progress;
    private bool _disposed;

    public ModelAssetManager(string configDirectory, HttpClient? httpClient = null)
    {
        if (string.IsNullOrWhiteSpace(configDirectory))
        {
            throw new ArgumentException("Config directory must be provided.", nameof(configDirectory));
        }

        _modelsDirectory = Path.Combine(configDirectory, "models");
        if (httpClient is not null)
        {
            _httpClient = httpClient;
            _ownsHttpClient = false;
        }
        else
        {
            _httpClient = new HttpClient
            {
                Timeout = TimeSpan.FromMinutes(3),
            };
            _httpClient.DefaultRequestHeaders.UserAgent.ParseAdd("XivFaceCap/2.0");
            _ownsHttpClient = true;
        }

        _progress = new ModelDownloadProgress(
            IsDownloading: false,
            CompletedFiles: 0,
            TotalFiles: DefaultModels.Count,
            CurrentFileName: string.Empty,
            BytesDownloaded: 0,
            TotalBytes: DefaultModels.Sum(m => m.ExpectedBytes),
            StatusMessage: "Idle",
            ErrorMessage: null);
    }

    public string ModelsDirectory => _modelsDirectory;

    public ModelDownloadProgress Progress
    {
        get
        {
            lock (_progressLock)
            {
                return _progress;
            }
        }
    }

    /// <summary>
    /// Fast non-blocking check whether all 3 ONNX model files exist locally with non-zero size.
    /// </summary>
    public bool AreModelsPresentLocally()
    {
        for (var i = 0; i < DefaultModels.Count; i++)
        {
            var path = Path.Combine(_modelsDirectory, DefaultModels[i].FileName);
            if (!File.Exists(path))
            {
                return false;
            }

            var info = new FileInfo(path);
            if (info.Length <= 0)
            {
                return false;
            }
        }

        return true;
    }

    /// <summary>
    /// Returns the local paths if all 3 models are present on disk.
    /// </summary>
    public bool TryGetLocalPaths(out ResolvedModelPaths? paths)
    {
        if (!AreModelsPresentLocally())
        {
            paths = null;
            return false;
        }

        paths = BuildResolvedPaths();
        return true;
    }

    /// <summary>
    /// Ensures all 3 ONNX models are downloaded into <c>&lt;ConfigDir&gt;/models/</c> and verified via SHA-256.
    /// Safe to await from background tasks; reports progress via <see cref="Progress"/> and optional <paramref name="onProgress"/>.
    /// </summary>
    public async Task<ResolvedModelPaths> EnsureModelsReadyAsync(
        IProgress<ModelDownloadProgress>? onProgress = null,
        CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        await _downloadLock.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            Directory.CreateDirectory(_modelsDirectory);

            var descriptors = DefaultModels;
            var manifestPath = Path.Combine(_modelsDirectory, "models-manifest.json");
            if (File.Exists(manifestPath))
            {
                descriptors = TryParseManifestFile(manifestPath) ?? descriptors;
            }

            // Fast path: verify cached files against known hashes before touching the network.
            if (await VerifyAllCachedAsync(descriptors, cancellationToken).ConfigureAwait(false))
            {
                var totalBytes = descriptors.Sum(m => m.ExpectedBytes);
                UpdateProgress(
                    new ModelDownloadProgress(
                        IsDownloading: false,
                        CompletedFiles: descriptors.Count,
                        TotalFiles: descriptors.Count,
                        CurrentFileName: string.Empty,
                        BytesDownloaded: totalBytes,
                        TotalBytes: totalBytes,
                        StatusMessage: "Models ready.",
                        ErrorMessage: null),
                    onProgress);
                return BuildResolvedPaths();
            }

            // Fetch remote manifest if available so CI-published models-v2 hashes are honored.
            var remoteManifest = await TryFetchRemoteManifestAsync(manifestPath, cancellationToken).ConfigureAwait(false);
            if (remoteManifest is not null)
            {
                descriptors = remoteManifest;
            }

            var grandTotalBytes = descriptors.Sum(m => Math.Max(0L, m.ExpectedBytes));
            long cumulativeBytes = 0;

            for (var i = 0; i < descriptors.Count; i++)
            {
                var model = descriptors[i];
                var targetPath = Path.Combine(_modelsDirectory, model.FileName);

                if (await VerifyFileHashAsync(targetPath, model.ExpectedBytes, model.ExpectedSha256, cancellationToken).ConfigureAwait(false))
                {
                    cumulativeBytes += Math.Max(0L, model.ExpectedBytes);
                    UpdateProgress(
                        new ModelDownloadProgress(
                            IsDownloading: true,
                            CompletedFiles: i + 1,
                            TotalFiles: descriptors.Count,
                            CurrentFileName: model.FileName,
                            BytesDownloaded: cumulativeBytes,
                            TotalBytes: grandTotalBytes,
                            StatusMessage: $"Verified {model.FileName}",
                            ErrorMessage: null),
                        onProgress);
                    continue;
                }

                await DownloadAndVerifyModelAsync(
                    model,
                    targetPath,
                    i,
                    descriptors.Count,
                    cumulativeBytes,
                    grandTotalBytes,
                    onProgress,
                    cancellationToken).ConfigureAwait(false);

                cumulativeBytes += Math.Max(0L, model.ExpectedBytes);
            }

            UpdateProgress(
                new ModelDownloadProgress(
                    IsDownloading: false,
                    CompletedFiles: descriptors.Count,
                    TotalFiles: descriptors.Count,
                    CurrentFileName: string.Empty,
                    BytesDownloaded: grandTotalBytes,
                    TotalBytes: grandTotalBytes,
                    StatusMessage: "All ONNX models verified and ready.",
                    ErrorMessage: null),
                onProgress);

            return BuildResolvedPaths();
        }
        catch (OperationCanceledException)
        {
            UpdateProgress(
                Progress with
                {
                    IsDownloading = false,
                    StatusMessage = "Model download canceled.",
                    ErrorMessage = null,
                },
                onProgress);
            throw;
        }
        catch (Exception ex)
        {
            UpdateProgress(
                Progress with
                {
                    IsDownloading = false,
                    StatusMessage = "Model download failed.",
                    ErrorMessage = ex.Message,
                },
                onProgress);
            throw;
        }
        finally
        {
            _downloadLock.Release();
        }
    }

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        _downloadLock.Dispose();
        if (_ownsHttpClient)
        {
            _httpClient.Dispose();
        }
    }

    private ResolvedModelPaths BuildResolvedPaths()
    {
        return new ResolvedModelPaths(
            Path.Combine(_modelsDirectory, FaceDetectorFileName),
            Path.Combine(_modelsDirectory, FaceLandmarksFileName),
            Path.Combine(_modelsDirectory, FaceBlendshapesFileName));
    }

    private async Task DownloadAndVerifyModelAsync(
        ModelAssetDescriptor model,
        string targetPath,
        int fileIndex,
        int totalFiles,
        long bytesBeforeFile,
        long grandTotalBytes,
        IProgress<ModelDownloadProgress>? onProgress,
        CancellationToken cancellationToken)
    {
        UpdateProgress(
            new ModelDownloadProgress(
                IsDownloading: true,
                CompletedFiles: fileIndex,
                TotalFiles: totalFiles,
                CurrentFileName: model.FileName,
                BytesDownloaded: bytesBeforeFile,
                TotalBytes: grandTotalBytes,
                StatusMessage: $"Downloading {model.FileName}...",
                ErrorMessage: null),
            onProgress);

        var tempPath = $"{targetPath}.{Guid.NewGuid():N}.tmp";
        try
        {
            using var response = await _httpClient.GetAsync(
                model.DownloadUrl,
                HttpCompletionOption.ResponseHeadersRead,
                cancellationToken).ConfigureAwait(false);
            response.EnsureSuccessStatusCode();

            var fileTotalBytes = response.Content.Headers.ContentLength ?? model.ExpectedBytes;
            var effectiveGrandTotal = Math.Max(grandTotalBytes, bytesBeforeFile + fileTotalBytes);

            await using var contentStream = await response.Content.ReadAsStreamAsync(cancellationToken).ConfigureAwait(false);
            using var hasher = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);

            long fileBytesRead = 0;
            await using (var fileStream = new FileStream(
                tempPath,
                FileMode.Create,
                FileAccess.Write,
                FileShare.None,
                bufferSize: 81_920,
                useAsync: true))
            {
                var buffer = new byte[81_920];
                int read;
                while ((read = await contentStream.ReadAsync(buffer, cancellationToken).ConfigureAwait(false)) > 0)
                {
                    await fileStream.WriteAsync(buffer.AsMemory(0, read), cancellationToken).ConfigureAwait(false);
                    hasher.AppendData(buffer, 0, read);
                    fileBytesRead += read;

                    UpdateProgress(
                        new ModelDownloadProgress(
                            IsDownloading: true,
                            CompletedFiles: fileIndex,
                            TotalFiles: totalFiles,
                            CurrentFileName: model.FileName,
                            BytesDownloaded: bytesBeforeFile + fileBytesRead,
                            TotalBytes: effectiveGrandTotal,
                            StatusMessage: $"Downloading {model.FileName} ({fileBytesRead / 1024} KB)...",
                            ErrorMessage: null),
                        onProgress);
                }
            }

            if (model.ExpectedBytes > 0 && fileBytesRead != model.ExpectedBytes)
            {
                throw new InvalidDataException(
                    $"Byte length mismatch for {model.FileName}: expected {model.ExpectedBytes} bytes, got {fileBytesRead} bytes.");
            }

            var actualHash = Convert.ToHexStringLower(hasher.GetHashAndReset());
            if (!string.IsNullOrWhiteSpace(model.ExpectedSha256)
                && !string.Equals(actualHash, model.ExpectedSha256, StringComparison.OrdinalIgnoreCase))
            {
                throw new InvalidDataException(
                    $"SHA-256 mismatch for {model.FileName}: expected {model.ExpectedSha256}, got {actualHash}.");
            }

            File.Move(tempPath, targetPath, overwrite: true);
        }
        finally
        {
            if (File.Exists(tempPath))
            {
                try
                {
                    File.Delete(tempPath);
                }
                catch
                {
                    // Best-effort cleanup of temp download file.
                }
            }
        }
    }

    private async Task<bool> VerifyAllCachedAsync(
        IReadOnlyList<ModelAssetDescriptor> descriptors,
        CancellationToken cancellationToken)
    {
        for (var i = 0; i < descriptors.Count; i++)
        {
            var path = Path.Combine(_modelsDirectory, descriptors[i].FileName);
            if (!await VerifyFileHashAsync(path, descriptors[i].ExpectedBytes, descriptors[i].ExpectedSha256, cancellationToken).ConfigureAwait(false))
            {
                return false;
            }
        }

        return true;
    }

    private static async Task<bool> VerifyFileHashAsync(
        string filePath,
        long expectedBytes,
        string expectedSha256,
        CancellationToken cancellationToken)
    {
        if (!File.Exists(filePath))
        {
            return false;
        }

        try
        {
            await using var stream = new FileStream(
                filePath,
                FileMode.Open,
                FileAccess.Read,
                FileShare.Read,
                bufferSize: 81_920,
                useAsync: true);

            if (stream.Length <= 0 || (expectedBytes > 0 && stream.Length != expectedBytes))
            {
                return false;
            }

            if (string.IsNullOrWhiteSpace(expectedSha256))
            {
                return true;
            }

            var hashBytes = await SHA256.HashDataAsync(stream, cancellationToken).ConfigureAwait(false);
            var actualHex = Convert.ToHexStringLower(hashBytes);
            return string.Equals(actualHex, expectedSha256, StringComparison.OrdinalIgnoreCase);
        }
        catch (IOException)
        {
            return false;
        }
    }

    private async Task<IReadOnlyList<ModelAssetDescriptor>?> TryFetchRemoteManifestAsync(
        string manifestCachePath,
        CancellationToken cancellationToken)
    {
        try
        {
            using var response = await _httpClient.GetAsync(ManifestUrl, cancellationToken).ConfigureAwait(false);
            if (!response.IsSuccessStatusCode)
            {
                return null;
            }

            var json = await response.Content.ReadAsStringAsync(cancellationToken).ConfigureAwait(false);
            var parsed = TryParseManifestJson(json);
            if (parsed is not null)
            {
                await File.WriteAllTextAsync(manifestCachePath, json, cancellationToken).ConfigureAwait(false);
            }

            return parsed;
        }
        catch
        {
            // Fall back cleanly to built-in pinned descriptors.
            return null;
        }
    }

    private static IReadOnlyList<ModelAssetDescriptor>? TryParseManifestFile(string path)
    {
        try
        {
            return TryParseManifestJson(File.ReadAllText(path));
        }
        catch
        {
            return null;
        }
    }

    private static IReadOnlyList<ModelAssetDescriptor>? TryParseManifestJson(string json)
    {
        try
        {
            using var doc = JsonDocument.Parse(json);
            if (!doc.RootElement.TryGetProperty("models", out var modelsElem) || modelsElem.ValueKind != JsonValueKind.Array)
            {
                return null;
            }

            var map = new Dictionary<string, ModelAssetDescriptor>(StringComparer.OrdinalIgnoreCase);
            foreach (var item in modelsElem.EnumerateArray())
            {
                var filename = item.TryGetProperty("filename", out var fn) ? fn.GetString() : null;
                var sha256 = item.TryGetProperty("sha256", out var sh) ? sh.GetString() : null;
                var bytes = item.TryGetProperty("bytes", out var by) && by.TryGetInt64(out var b) ? b : 0L;
                var url = item.TryGetProperty("downloadUrl", out var dl) ? dl.GetString() : null;

                if (string.IsNullOrWhiteSpace(filename) || string.IsNullOrWhiteSpace(sha256))
                {
                    continue;
                }

                map[filename] = new ModelAssetDescriptor(
                    filename,
                    string.IsNullOrWhiteSpace(url) ? $"{ReleaseBaseUrl}/{filename}" : url,
                    bytes,
                    sha256);
            }

            if (map.TryGetValue(FaceDetectorFileName, out var detector)
                && map.TryGetValue(FaceLandmarksFileName, out var landmarks)
                && map.TryGetValue(FaceBlendshapesFileName, out var blendshapes))
            {
                return [detector, landmarks, blendshapes];
            }

            return null;
        }
        catch
        {
            return null;
        }
    }

    private void UpdateProgress(ModelDownloadProgress progress, IProgress<ModelDownloadProgress>? onProgress)
    {
        lock (_progressLock)
        {
            _progress = progress;
        }

        onProgress?.Report(progress);
    }
}
