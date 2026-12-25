using XivFaceCap.Core.Profiles;
using Xunit;

namespace XivFaceCap.Core.Tests.Profiles;

public sealed class ProfileSerializerTests
{
    [Fact]
    public void SerializeAndDeserialize_RoundTripsAndNormalizesQuaternions()
    {
        var profile = new RigPoseProfile
        {
            SchemaVersion = RigPoseProfile.CurrentSchemaVersion,
            Id = "midlander_f_test",
            Name = "Midlander Female Test",
            RaceId = 1,
            TribeId = 1,
            Gender = 1,
            HeadId = 3,
            ReferenceHeadScale = 1.05f,
            Source = "bootstrap",
            CreatedUtc = new DateTimeOffset(2026, 5, 1, 12, 0, 0, TimeSpan.Zero),
            Entries = new Dictionary<string, List<BoneDeltaEntry>>(StringComparer.Ordinal)
            {
                ["jawOpen"] =
                [
                    new BoneDeltaEntry
                    {
                        BoneName = "j_f_ago",
                        Translation = [0.0f, -0.01f, 0.002f],
                        // Unnormalized negative-W quaternion (equivalent to [0, 0.6, 0, 0.8])
                        Rotation = [0f, -1.2f, 0f, -1.6f],
                    },
                ],
            },
        };

        string json = ProfileSerializer.Serialize(profile);
        Assert.DoesNotContain("\r\n", json, StringComparison.Ordinal);

        RigPoseProfile loaded = ProfileSerializer.Deserialize(json);
        Assert.Equal(profile.SchemaVersion, loaded.SchemaVersion);
        Assert.Equal(profile.Id, loaded.Id);
        Assert.Equal(profile.Name, loaded.Name);
        Assert.Equal(profile.ReferenceHeadScale, loaded.ReferenceHeadScale, 5);

        BoneDeltaEntry entry = Assert.Single(loaded.Entries["jawOpen"]);
        Assert.Equal("j_f_ago", entry.BoneName);
        Assert.Equal(-0.01f, entry.Translation[1], 5);
        Assert.Equal(0.0f, entry.Rotation[0], 5);
        Assert.Equal(0.6f, entry.Rotation[1], 5);
        Assert.Equal(0.0f, entry.Rotation[2], 5);
        Assert.Equal(0.8f, entry.Rotation[3], 5);
    }

    [Fact]
    public void Validate_RejectsAllInvalidProfileFields()
    {
        Assert.False(ProfileSerializer.Validate(null).IsValid);

        Assert.False(ProfileSerializer.Validate(CreateValidProfile() with { SchemaVersion = 2 }).IsValid);
        Assert.False(ProfileSerializer.Validate(CreateValidProfile() with { Id = "   " }).IsValid);
        Assert.False(ProfileSerializer.Validate(CreateValidProfile() with { ReferenceHeadScale = 0f }).IsValid);
        Assert.False(ProfileSerializer.Validate(CreateValidProfile() with { ReferenceHeadScale = -1f }).IsValid);
        Assert.False(ProfileSerializer.Validate(CreateValidProfile() with { ReferenceHeadScale = float.NaN }).IsValid);
        Assert.False(ProfileSerializer.Validate(CreateValidProfile() with { Entries = null! }).IsValid);

        // Non-canonical PascalCase blendshape key
        Assert.False(ProfileSerializer.Validate(CreateValidProfile() with
        {
            Entries = new Dictionary<string, List<BoneDeltaEntry>>(StringComparer.Ordinal)
            {
                ["JawOpen"] = [new BoneDeltaEntry { BoneName = "j_f_ago" }],
            },
        }).IsValid);

        // Null entry list
        Assert.False(ProfileSerializer.Validate(CreateValidProfile() with
        {
            Entries = new Dictionary<string, List<BoneDeltaEntry>>(StringComparer.Ordinal)
            {
                ["jawOpen"] = null!,
            },
        }).IsValid);

        // Empty boneName
        Assert.False(ProfileSerializer.Validate(CreateValidProfile() with
        {
            Entries = new Dictionary<string, List<BoneDeltaEntry>>(StringComparer.Ordinal)
            {
                ["jawOpen"] = [new BoneDeltaEntry { BoneName = "" }],
            },
        }).IsValid);

        // Wrong translation length
        Assert.False(ProfileSerializer.Validate(CreateValidProfile() with
        {
            Entries = new Dictionary<string, List<BoneDeltaEntry>>(StringComparer.Ordinal)
            {
                ["jawOpen"] = [new BoneDeltaEntry { BoneName = "j_f_ago", Translation = [0f, 0f] }],
            },
        }).IsValid);

        // Non-finite translation
        Assert.False(ProfileSerializer.Validate(CreateValidProfile() with
        {
            Entries = new Dictionary<string, List<BoneDeltaEntry>>(StringComparer.Ordinal)
            {
                ["jawOpen"] = [new BoneDeltaEntry { BoneName = "j_f_ago", Translation = [0f, float.NaN, 0f] }],
            },
        }).IsValid);

        // Wrong rotation length
        Assert.False(ProfileSerializer.Validate(CreateValidProfile() with
        {
            Entries = new Dictionary<string, List<BoneDeltaEntry>>(StringComparer.Ordinal)
            {
                ["jawOpen"] = [new BoneDeltaEntry { BoneName = "j_f_ago", Rotation = [0f, 0f, 1f] }],
            },
        }).IsValid);

        // Non-finite rotation
        Assert.False(ProfileSerializer.Validate(CreateValidProfile() with
        {
            Entries = new Dictionary<string, List<BoneDeltaEntry>>(StringComparer.Ordinal)
            {
                ["jawOpen"] = [new BoneDeltaEntry { BoneName = "j_f_ago", Rotation = [0f, float.PositiveInfinity, 0f, 1f] }],
            },
        }).IsValid);

        // Zero-length rotation quaternion
        Assert.False(ProfileSerializer.Validate(CreateValidProfile() with
        {
            Entries = new Dictionary<string, List<BoneDeltaEntry>>(StringComparer.Ordinal)
            {
                ["jawOpen"] = [new BoneDeltaEntry { BoneName = "j_f_ago", Rotation = [0f, 0f, 0f, 0f] }],
            },
        }).IsValid);
    }

    [Fact]
    public void Deserialize_InvalidJsonOrSchema_ThrowsInvalidDataException()
    {
        Assert.Throws<InvalidDataException>(() => ProfileSerializer.Deserialize(""));
        Assert.Throws<InvalidDataException>(() => ProfileSerializer.Deserialize("{ not json"));
        Assert.Throws<InvalidDataException>(() => ProfileSerializer.Deserialize("null"));
        Assert.Throws<InvalidDataException>(() => ProfileSerializer.Deserialize("""{"schemaVersion":99,"id":"bad","referenceHeadScale":1.0,"entries":{}}"""));
    }

    [Fact]
    public void SaveAndLoadFromFile_CreatesParentDirectoryAndRoundTrips()
    {
        string tempRoot = Path.Combine(Path.GetTempPath(), $"xivfacecap_test_{Guid.NewGuid():N}");
        string filePath = Path.Combine(tempRoot, "nested", "profile.json");

        try
        {
            RigPoseProfile profile = CreateValidProfile();
            ProfileSerializer.SaveToFile(filePath, profile);
            Assert.True(File.Exists(filePath));

            RigPoseProfile loaded = ProfileSerializer.LoadFromFile(filePath);
            Assert.Equal(profile.Id, loaded.Id);
            Assert.Single(loaded.Entries["jawOpen"]);
        }
        finally
        {
            if (Directory.Exists(tempRoot))
            {
                Directory.Delete(tempRoot, recursive: true);
            }
        }
    }

    [Fact]
    public void LoadFromFile_ShippedDawntrailBaseTemplate_IsValid()
    {
        string repoRoot = FindRepoRoot();
        string templatePath = Path.Combine(repoRoot, "src", "XivFaceCap.Plugin", "Profiles", "dawntrail_base_template.json");

        RigPoseProfile template = ProfileSerializer.LoadFromFile(templatePath);

        Assert.Equal(RigPoseProfile.CurrentSchemaVersion, template.SchemaVersion);
        Assert.Equal("dawntrail_base_template", template.Id);
        Assert.Equal(1.0f, template.ReferenceHeadScale, 5);
        Assert.NotNull(template.Entries);
    }

    [Fact]
    public void RoundTrip_FaceRigProfile_PreservesAndNormalizesRigData()
    {
        var profile = new RigPoseProfile
        {
            SchemaVersion = RigPoseProfile.CurrentSchemaVersion,
            Id = "face_rig_roundtrip",
            Name = "FaceRig Roundtrip",
            ReferenceHeadScale = 1.0f,
            Source = "posegraph-rig",
            FaceRig = new FaceRigData
            {
                AnimationsSampled = 12,
                FramesSampled = 340,
                SkeletonPath = "chara/human/c0101/skeleton/face/f0001/skl_c0101f0001.sklb",
                Bones =
                [
                    new FaceRigBone
                    {
                        Name = "j_kao",
                        ParentIndex = -1,
                        RefTranslation = [0f, 1.6f, 0f],
                        RefRotation = [0f, 0f, 0f, -2f], // unnormalized & negative W
                    },
                    new FaceRigBone
                    {
                        Name = "j_f_uslip_l",
                        ParentIndex = 0,
                        RefTranslation = [0.025f, -0.05f, 0.08f],
                        RefRotation = [0f, 0f, 0f, 1f],
                        RotMin = [-0.1f, -0.1f, -0.1f],
                        RotMax = [0.1f, 0.1f, 0.1f],
                        TransMin = [-0.005f, -0.006f, -0.004f],
                        TransMax = [0.005f, 0.006f, 0.004f],
                        TransToRot = [0f, 0f, 0f, 10f, 0f, 0f, 0f, 0f, 0f],
                    },
                ],
                Extremes = new Dictionary<string, List<BoneDeltaEntry>>(StringComparer.Ordinal)
                {
                    ["jaw"] =
                    [
                        new BoneDeltaEntry
                        {
                            BoneName = "j_f_ago",
                            Translation = [0f, 0f, 0f],
                            Rotation = [0f, 0f, -0.2f, -0.9797959f],
                        },
                    ],
                },
            },
        };

        string json = ProfileSerializer.Serialize(profile);
        Assert.Contains("\"faceRig\"", json, StringComparison.Ordinal);

        RigPoseProfile parsed = ProfileSerializer.Deserialize(json);
        Assert.True(parsed.HasFaceRig);
        Assert.Equal(12, parsed.FaceRig!.AnimationsSampled);
        Assert.Equal(340, parsed.FaceRig.FramesSampled);
        Assert.Equal(2, parsed.FaceRig.Bones.Count);
        Assert.Equal(1f, parsed.FaceRig.Bones[0].RefRotation[3], 5);
        Assert.Equal(10f, parsed.FaceRig.Bones[1].TransToRot[3], 5);
        Assert.True(parsed.FaceRig.Extremes["jaw"][0].Rotation[3] >= 0f);
    }

    [Fact]
    public void Validate_RejectsInvalidFaceRigParentAndArrayLengths()
    {
        var invalid = CreateValidProfile() with
        {
            FaceRig = new FaceRigData
            {
                Bones =
                [
                    new FaceRigBone
                    {
                        Name = "j_f_ago",
                        ParentIndex = 5,
                        TransToRot = [1f, 2f],
                    },
                ],
            },
        };

        ProfileValidationResult validation = ProfileSerializer.Validate(invalid);
        Assert.False(validation.IsValid);
        Assert.Contains(validation.Errors, static e => e.Contains("parentIndex", StringComparison.OrdinalIgnoreCase));
        Assert.Contains(validation.Errors, static e => e.Contains("transToRot", StringComparison.OrdinalIgnoreCase));
    }

    private static RigPoseProfile CreateValidProfile()
    {
        return new RigPoseProfile
        {
            SchemaVersion = RigPoseProfile.CurrentSchemaVersion,
            Id = "valid_test",
            Name = "Valid Test",
            ReferenceHeadScale = 1.0f,
            Entries = new Dictionary<string, List<BoneDeltaEntry>>(StringComparer.Ordinal)
            {
                ["jawOpen"] =
                [
                    new BoneDeltaEntry
                    {
                        BoneName = "j_f_ago",
                        Translation = [0f, -0.005f, 0f],
                        Rotation = [0f, 0f, 0f, 1f],
                    },
                ],
            },
        };
    }

    private static string FindRepoRoot()
    {
        DirectoryInfo? dir = new(AppContext.BaseDirectory);
        while (dir is not null)
        {
            if (File.Exists(Path.Combine(dir.FullName, "XivFaceCap.sln")))
            {
                return dir.FullName;
            }

            dir = dir.Parent;
        }

        throw new DirectoryNotFoundException("Could not locate repository root containing XivFaceCap.sln.");
    }
}
