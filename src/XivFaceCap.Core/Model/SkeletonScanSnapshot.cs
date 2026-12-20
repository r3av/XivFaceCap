namespace XivFaceCap.Core.Model;

/// <summary>
/// Snapshot of an actor's live facial skeleton metadata and rest transforms.
/// </summary>
public sealed record SkeletonScanSnapshot(
    ActorFaceMetadata Actor,
    IReadOnlyList<ScannedBoneInfo> Bones,
    DateTimeOffset CapturedUtc);
