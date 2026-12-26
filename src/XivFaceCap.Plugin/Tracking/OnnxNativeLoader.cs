using System.Reflection;
using System.Runtime.InteropServices;
using Microsoft.ML.OnnxRuntime;

namespace XivFaceCap.Plugin.Tracking;

/// <summary>
/// Registers a custom <see cref="NativeLibrary.SetDllImportResolver"/> on the
/// <c>Microsoft.ML.OnnxRuntime</c> assembly so <c>onnxruntime.dll</c> loads reliably
/// inside Dalamud's isolated <c>AssemblyLoadContext</c>.
/// </summary>
public static class OnnxNativeLoader
{
    private static readonly object SyncLock = new();
    private static bool _registered;
    private static string? _pluginDirectory;
    private static string? _resolvedLibraryPath;

    public static bool IsRegistered
    {
        get
        {
            lock (SyncLock)
            {
                return _registered;
            }
        }
    }

    public static string? ResolvedLibraryPath
    {
        get
        {
            lock (SyncLock)
            {
                return _resolvedLibraryPath;
            }
        }
    }

    /// <summary>
    /// Registers the native DLL resolver before the first <see cref="InferenceSession"/> is created.
    /// Safe to call multiple times; subsequent calls update the search directory if provided.
    /// </summary>
    public static void EnsureRegistered(string? pluginDirectory = null)
    {
        lock (SyncLock)
        {
            if (!string.IsNullOrWhiteSpace(pluginDirectory))
            {
                _pluginDirectory = pluginDirectory;
            }
            else if (string.IsNullOrWhiteSpace(_pluginDirectory))
            {
                var assemblyLocation = typeof(OnnxNativeLoader).Assembly.Location;
                _pluginDirectory = !string.IsNullOrWhiteSpace(assemblyLocation)
                    ? Path.GetDirectoryName(assemblyLocation)
                    : AppContext.BaseDirectory;
            }

            if (_registered)
            {
                return;
            }

            var ortAssembly = typeof(InferenceSession).Assembly;
            try
            {
                NativeLibrary.SetDllImportResolver(ortAssembly, ResolveOnnxNativeLibrary);
            }
            catch (InvalidOperationException)
            {
                // A resolver is already registered for this assembly in the current ALC.
            }

            _registered = true;
        }
    }

    private static IntPtr ResolveOnnxNativeLibrary(string libraryName, Assembly assembly, DllImportSearchPath? searchPath)
    {
        if (!IsOnnxRuntimeLibrary(libraryName))
        {
            return IntPtr.Zero;
        }

        string? baseDir;
        lock (SyncLock)
        {
            baseDir = _pluginDirectory;
        }

        if (string.IsNullOrWhiteSpace(baseDir))
        {
            var assemblyLocation = assembly.Location;
            baseDir = !string.IsNullOrWhiteSpace(assemblyLocation)
                ? Path.GetDirectoryName(assemblyLocation)
                : AppContext.BaseDirectory;
        }

        if (!string.IsNullOrWhiteSpace(baseDir))
        {
            foreach (var candidate in EnumerateCandidatePaths(baseDir, libraryName))
            {
                if (File.Exists(candidate) && NativeLibrary.TryLoad(candidate, out var handle))
                {
                    lock (SyncLock)
                    {
                        _resolvedLibraryPath = candidate;
                    }

                    return handle;
                }
            }
        }

        return NativeLibrary.TryLoad(libraryName, assembly, searchPath, out var fallbackHandle)
            ? fallbackHandle
            : IntPtr.Zero;
    }

    private static bool IsOnnxRuntimeLibrary(string libraryName)
    {
        var normalized = Path.GetFileNameWithoutExtension(libraryName);
        return normalized.Equals("onnxruntime", StringComparison.OrdinalIgnoreCase)
            || normalized.Equals("libonnxruntime", StringComparison.OrdinalIgnoreCase)
            || normalized.Equals("onnxruntime_providers_shared", StringComparison.OrdinalIgnoreCase);
    }

    private static IEnumerable<string> EnumerateCandidatePaths(string baseDir, string libraryName)
    {
        if (OperatingSystem.IsWindows())
        {
            var fileName = libraryName.EndsWith(".dll", StringComparison.OrdinalIgnoreCase)
                ? libraryName
                : $"{libraryName}.dll";

            yield return Path.Combine(baseDir, fileName);
            yield return Path.Combine(baseDir, "runtimes", "win-x64", "native", fileName);
            yield return Path.Combine(baseDir, "native", fileName);
            yield break;
        }

        if (OperatingSystem.IsLinux())
        {
            var fileName = libraryName.StartsWith("lib", StringComparison.Ordinal)
                ? (libraryName.EndsWith(".so", StringComparison.Ordinal) ? libraryName : $"{libraryName}.so")
                : $"lib{libraryName}.so";

            yield return Path.Combine(baseDir, fileName);
            yield return Path.Combine(baseDir, "runtimes", "linux-x64", "native", fileName);
            yield return Path.Combine(baseDir, "native", fileName);
        }
    }
}
