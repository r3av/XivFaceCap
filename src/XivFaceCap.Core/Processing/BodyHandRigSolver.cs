using System.Numerics;
using XivFaceCap.Core.Model;

namespace XivFaceCap.Core.Processing;

/// <summary>
/// Pure-BCL solver turning MediaPipe Pose (33 world landmarks) and Hand (21 world landmarks per hand)
/// into smoothed, calibrated, interpolated FFXIV character-model-space spine, arm, wrist, and finger targets.
/// </summary>
public sealed class BodyHandRigSolver
{
    private const float DegToRad = MathF.PI / 180f;
    private const float MinVisibilityUpper = 0.45f;
    private const float MinVisibilityForearm = 0.40f;
    private const float HipPitchVisStart = 0.45f;
    private const float HipPitchVisFull = 0.70f;
    private const float MinVecLenSq = 1e-6f;
    private const float QuaternionEpsilonSq = 1e-12f;

    private const float SpinePitchMinRad = -25f * DegToRad;
    private const float SpinePitchMaxRad = 30f * DegToRad;
    private const float SpineYawMaxRad = 35f * DegToRad;
    private const float SpineRollMaxRad = 25f * DegToRad;

    private const float ClavicleRollMaxRad = 18f * DegToRad;
    private const float ClavicleYawMaxRad = 10f * DegToRad;
    private const float HumeralTwistMaxRad = 75f * DegToRad;
    private const float ForearmTwistMaxRad = 85f * DegToRad;
    private const float ForearmTwistShare = 0.65f;
    private const float WristMaxDeviationRad = 75f * DegToRad;

    private const float McpCurlMinRad = -12f * DegToRad;
    private const float McpCurlMaxRad = 95f * DegToRad;
    private const float McpSplayMaxRad = 22f * DegToRad;
    private const float PipCurlMaxRad = 110f * DegToRad;
    private const float DipCurlMaxRad = 85f * DegToRad;
    private const float ThumbMaxDeviationRad = 60f * DegToRad;

    private const float IndexRestFanRad = 6f * DegToRad;
    private const float MiddleRestFanRad = 0f;
    private const float RingRestFanRad = -5f * DegToRad;
    private const float PinkyRestFanRad = -11f * DegToRad;

    private const float RampUpSeconds = 0.15f;
    private const float GraceHoldSeconds = 0.15f;
    private const float RampDownSeconds = 0.35f;

    private const float MaxMinCutoff = 6.0f;
    private const float MinMinCutoff = 0.6f;
    private const float MaxBeta = 1.4f;
    private const float MinBeta = 0.08f;
    private const float DefaultDCutoff = 1.0f;

    private const float MinPacketIntervalSeconds = 1f / 120f;
    private const float MaxPacketIntervalSeconds = 1f / 10f;
    private const float DefaultPacketIntervalSeconds = 1f / 30f;
    private const float PacketIntervalEmaAlpha = 0.2f;

    private static readonly Vector3 RestThumbDirInPalm = Vector3.Normalize(new Vector3(0.72f, -0.48f, 0.50f));

    // Spine calibration state
    private bool _isCalibrating;
    private bool _hasSpineCalibration;
    private double _calibPitchSum;
    private double _calibYawSum;
    private double _calibRollSum;
    private int _calibSampleCount;
    private float _neutralSpinePitch;
    private float _neutralSpineYaw;
    private float _neutralSpineRoll;

    // Presence ramp state
    private readonly PresenceChannel _spinePresence = new();
    private readonly PresenceChannel _leftUpperPresence = new();
    private readonly PresenceChannel _leftForearmPresence = new();
    private readonly PresenceChannel _leftWristPresence = new();
    private readonly PresenceChannel _rightUpperPresence = new();
    private readonly PresenceChannel _rightForearmPresence = new();
    private readonly PresenceChannel _rightWristPresence = new();
    private readonly PresenceChannel _leftHandPresence = new();
    private readonly PresenceChannel _rightHandPresence = new();

    // One Euro filters (stepped only on new tracking packets)
    private readonly QuatFilter _spineFilter = new();
    private readonly ArmFilter _leftArmFilter = new();
    private readonly ArmFilter _rightArmFilter = new();
    private readonly HandFilter _leftHandFilter = new();
    private readonly HandFilter _rightHandFilter = new();

    // Render-rate inter-packet interpolation state
    private BodyPoseOutput _filteredUnmirrored = BodyPoseOutput.Empty;
    private BodyPoseOutput _interpFromUnmirrored = BodyPoseOutput.Empty;
    private BodyPoseOutput _lastDisplayedUnmirrored = BodyPoseOutput.Empty;
    private bool _hasInterpStart;
    private bool _hasPacketInterval;
    private bool _lastDisplayedMatchesTarget = true;
    private float _estimatedPacketIntervalSeconds = DefaultPacketIntervalSeconds;
    private float _interpElapsedSeconds;

    public void BeginCalibration()
    {
        _isCalibrating = true;
        _calibPitchSum = 0.0;
        _calibYawSum = 0.0;
        _calibRollSum = 0.0;
        _calibSampleCount = 0;
        ResetInterpolation();
    }

    public void ResetCalibration()
    {
        _isCalibrating = false;
        _hasSpineCalibration = false;
        _calibPitchSum = 0.0;
        _calibYawSum = 0.0;
        _calibRollSum = 0.0;
        _calibSampleCount = 0;
        _neutralSpinePitch = 0f;
        _neutralSpineYaw = 0f;
        _neutralSpineRoll = 0f;
        ResetInterpolation();
    }

    public void ResetFilters()
    {
        _spineFilter.Reset();
        _leftArmFilter.Reset();
        _rightArmFilter.Reset();
        _leftHandFilter.Reset();
        _rightHandFilter.Reset();
        _spinePresence.Reset();
        _leftUpperPresence.Reset();
        _leftForearmPresence.Reset();
        _leftWristPresence.Reset();
        _rightUpperPresence.Reset();
        _rightForearmPresence.Reset();
        _rightWristPresence.Reset();
        _leftHandPresence.Reset();
        _rightHandPresence.Reset();
        _filteredUnmirrored = BodyPoseOutput.Empty;
        _interpFromUnmirrored = BodyPoseOutput.Empty;
        _lastDisplayedUnmirrored = BodyPoseOutput.Empty;
        ResetInterpolation();
    }

    public BodyPoseOutput Process(
        BodyPoseFrame? pose,
        HandLandmarksFrame? leftHand,
        HandLandmarksFrame? rightHand,
        MacroSettings settings,
        bool isNewPacket,
        float filterDeltaSeconds,
        float renderDeltaSeconds,
        bool isTrackingLost,
        float fadeT,
        bool isCalibrating)
    {
        ArgumentNullException.ThrowIfNull(settings);

        float safeRenderDelta = float.IsFinite(renderDeltaSeconds) && renderDeltaSeconds > 0f ? renderDeltaSeconds : 0f;
        float safeFilterDelta = float.IsFinite(filterDeltaSeconds) && filterDeltaSeconds > 0f ? filterDeltaSeconds : 0f;
        float safeFadeT = float.IsFinite(fadeT) ? Math.Clamp(fadeT, 0f, 1f) : 0f;

        bool bodyEnabled = settings.EnableBody && settings.BodyGain > 1e-4f;
        bool handsEnabled = settings.EnableHands && settings.HandsGain > 1e-4f;
        bool spineEnabled = bodyEnabled && settings.EnableSpineTracking;
        bool armsEnabled = bodyEnabled && settings.EnableArmTracking;

        if (!spineEnabled && !armsEnabled && !handsEnabled)
        {
            ResetInterpolation();
            return BodyPoseOutput.Empty;
        }

        // Sync calibration transition with NeutralCalibrator.
        if (isCalibrating && !_isCalibrating)
        {
            BeginCalibration();
        }
        else if (!isCalibrating && _isCalibrating)
        {
            FinalizeCalibration();
        }

        if (isTrackingLost && settings.TrackingLostMode == TrackingLostMode.Freeze)
        {
            BodyPoseOutput frozen = _lastDisplayedUnmirrored;
            return settings.MirrorMode ? MirrorOutput(frozen) : frozen;
        }

        float retention = isTrackingLost && settings.TrackingLostMode == TrackingLostMode.FadeToNeutral
            ? 1f - safeFadeT
            : 1f;

        if (isNewPacket || isTrackingLost)
        {
            bool canInterpolate = !isTrackingLost && !isCalibrating && _hasInterpStart && settings.Smoothing > 0f;
            if (canInterpolate)
            {
                _interpFromUnmirrored = _lastDisplayedMatchesTarget ? _filteredUnmirrored : _lastDisplayedUnmirrored;
                float measured = Math.Clamp(safeFilterDelta, MinPacketIntervalSeconds, MaxPacketIntervalSeconds);
                _estimatedPacketIntervalSeconds = _hasPacketInterval
                    ? (_estimatedPacketIntervalSeconds * (1f - PacketIntervalEmaAlpha)) + (measured * PacketIntervalEmaAlpha)
                    : measured;
                _hasPacketInterval = true;
                _interpElapsedSeconds = safeRenderDelta;
            }

            BodyPoseOutput solved = SolveAndFilterPacket(
                isTrackingLost ? null : pose,
                isTrackingLost ? null : leftHand,
                isTrackingLost ? null : rightHand,
                settings,
                spineEnabled,
                armsEnabled,
                handsEnabled,
                safeFilterDelta,
                isTrackingLost,
                isCalibrating);

            _filteredUnmirrored = solved;

            if (!isTrackingLost && !isCalibrating && settings.Smoothing > 0f)
            {
                if (!_hasInterpStart)
                {
                    _interpFromUnmirrored = solved;
                    _hasInterpStart = true;
                    _interpElapsedSeconds = _estimatedPacketIntervalSeconds;
                    _lastDisplayedMatchesTarget = true;
                }
            }
            else
            {
                ResetInterpolation();
            }
        }
        else
        {
            _interpElapsedSeconds += safeRenderDelta;
        }

        BodyPoseOutput unmirrored;
        if (!isTrackingLost && _hasInterpStart && settings.Smoothing > 0f)
        {
            float interval = Math.Clamp(_estimatedPacketIntervalSeconds, MinPacketIntervalSeconds, MaxPacketIntervalSeconds);
            float t = Math.Clamp(_interpElapsedSeconds / interval, 0f, 1f);
            if (t < 0.9999f)
            {
                unmirrored = InterpolateOutput(_interpFromUnmirrored, _filteredUnmirrored, t);
                _lastDisplayedMatchesTarget = false;
            }
            else
            {
                unmirrored = _filteredUnmirrored;
                _lastDisplayedMatchesTarget = true;
            }
        }
        else
        {
            unmirrored = _filteredUnmirrored;
            _lastDisplayedMatchesTarget = true;
        }

        if (isTrackingLost && retention < 1f)
        {
            unmirrored = ScaleOutputWeights(unmirrored, retention);
        }

        if (!spineEnabled)
        {
            unmirrored = unmirrored with { SpineWeight = 0f, SpineRotationDelta = Quaternion.Identity };
        }

        if (!armsEnabled)
        {
            unmirrored = unmirrored with { LeftArm = ArmPoseTarget.Empty, RightArm = ArmPoseTarget.Empty };
        }

        if (!handsEnabled)
        {
            unmirrored = unmirrored with { LeftHand = HandPoseTarget.Empty, RightHand = HandPoseTarget.Empty };
        }

        bool anyActive = unmirrored.SpineWeight > 1e-4f
            || unmirrored.LeftArm.UpperArmWeight > 1e-4f
            || unmirrored.LeftArm.ForearmWeight > 1e-4f
            || unmirrored.LeftArm.WristWeight > 1e-4f
            || unmirrored.RightArm.UpperArmWeight > 1e-4f
            || unmirrored.RightArm.ForearmWeight > 1e-4f
            || unmirrored.RightArm.WristWeight > 1e-4f
            || unmirrored.LeftHand.Weight > 1e-4f
            || unmirrored.RightHand.Weight > 1e-4f;

        unmirrored = unmirrored with { HasAnyActive = anyActive };
        _lastDisplayedUnmirrored = unmirrored;

        return settings.MirrorMode ? MirrorOutput(unmirrored) : unmirrored;
    }

    public static Vector3 MpToFfxiv(Vector3 mp)
    {
        return new Vector3(mp.X, -mp.Y, -mp.Z);
    }

    public static Quaternion BuildLimbBasis(Vector3 dir, Vector3 refUp, bool isLeft)
    {
        if (!TryNormalize(dir, out Vector3 d))
        {
            return Quaternion.Identity;
        }

        Vector3 col0 = isLeft ? d : -d;
        Vector3 proj = refUp - (Vector3.Dot(refUp, col0) * col0);
        if (!TryNormalize(proj, out Vector3 col1))
        {
            Vector3 fallback = MathF.Abs(col0.Y) < 0.9f ? Vector3.UnitY : Vector3.UnitZ;
            proj = fallback - (Vector3.Dot(fallback, col0) * col0);
            if (!TryNormalize(proj, out col1))
            {
                return Quaternion.Identity;
            }
        }

        Vector3 col2 = Vector3.Cross(col0, col1);
        if (!TryNormalize(col2, out col2))
        {
            return Quaternion.Identity;
        }

        return MatrixToQuaternion(col0, col1, col2);
    }

    public static Quaternion FromToRotation(Vector3 from, Vector3 to)
    {
        if (!TryNormalize(from, out Vector3 f) || !TryNormalize(to, out Vector3 t))
        {
            return Quaternion.Identity;
        }

        float dot = Math.Clamp(Vector3.Dot(f, t), -1f, 1f);
        if (dot > 0.99999f)
        {
            return Quaternion.Identity;
        }

        if (dot < -0.99999f)
        {
            Vector3 ortho = MathF.Abs(f.X) < 0.9f ? Vector3.UnitX : Vector3.UnitY;
            Vector3 axis = Vector3.Normalize(Vector3.Cross(f, ortho));
            return Quaternion.Normalize(Quaternion.CreateFromAxisAngle(axis, MathF.PI));
        }

        Vector3 c = Vector3.Cross(f, t);
        var q = new Quaternion(c.X, c.Y, c.Z, 1f + dot);
        return EnsurePositiveW(SanitizeQuaternion(q));
    }

    public static BodyPoseOutput MirrorOutput(BodyPoseOutput input)
    {
        ArgumentNullException.ThrowIfNull(input);
        if (!input.HasAnyActive)
        {
            return BodyPoseOutput.Empty;
        }

        return new BodyPoseOutput(
            HasAnyActive: input.HasAnyActive,
            SpineWeight: input.SpineWeight,
            SpineRotationDelta: TrackingPipeline.MirrorQuaternion(input.SpineRotationDelta),
            LeftArm: MirrorArm(input.RightArm),
            RightArm: MirrorArm(input.LeftArm),
            LeftHand: input.RightHand,
            RightHand: input.LeftHand);
    }

    private BodyPoseOutput SolveAndFilterPacket(
        BodyPoseFrame? pose,
        HandLandmarksFrame? leftHand,
        HandLandmarksFrame? rightHand,
        MacroSettings settings,
        bool spineEnabled,
        bool armsEnabled,
        bool handsEnabled,
        float filterDelta,
        bool isTrackingLost,
        bool isCalibrating)
    {
        float safeSmoothing = float.IsFinite(settings.Smoothing) ? Math.Clamp(settings.Smoothing, 0f, 1f) : 0f;
        float minCutoff = MaxMinCutoff * MathF.Pow(MinMinCutoff / MaxMinCutoff, safeSmoothing);
        float beta = MaxBeta * MathF.Pow(MinBeta / MaxBeta, safeSmoothing);
        bool bypassFilter = safeSmoothing <= 0f;

        // 1. Spine
        bool spineVisible = false;
        Quaternion rawSpine = Quaternion.Identity;
        if (spineEnabled && pose is not null)
        {
            spineVisible = TrySolveSpine(pose.Landmarks, settings.BodyGain, isCalibrating, out rawSpine);
        }

        float spineWeight = _spinePresence.Step(spineVisible, filterDelta, isTrackingLost);
        Quaternion filteredSpine = spineVisible
            ? (bypassFilter ? _spineFilter.Bypass(rawSpine) : _spineFilter.Filter(rawSpine, minCutoff, beta, DefaultDCutoff, filterDelta))
            : _spineFilter.LastOrIdentity;

        // 2. Arms (left = pose 11,13,15; right = pose 12,14,16)
        ArmPoseTarget leftArm = SolveArmChannel(
            pose, leftHand, isLeft: true, armsEnabled, handsEnabled, settings.BodyGain,
            _leftUpperPresence, _leftForearmPresence, _leftWristPresence, _leftArmFilter,
            minCutoff, beta, bypassFilter, filterDelta, isTrackingLost);

        ArmPoseTarget rightArm = SolveArmChannel(
            pose, rightHand, isLeft: false, armsEnabled, handsEnabled, settings.BodyGain,
            _rightUpperPresence, _rightForearmPresence, _rightWristPresence, _rightArmFilter,
            minCutoff, beta, bypassFilter, filterDelta, isTrackingLost);

        // 3. Hands & Fingers
        HandPoseTarget leftHandOut = SolveHandChannel(
            leftHand, isLeft: true, handsEnabled, settings.HandsGain,
            _leftHandPresence, _leftHandFilter, minCutoff, beta, bypassFilter, filterDelta, isTrackingLost);

        HandPoseTarget rightHandOut = SolveHandChannel(
            rightHand, isLeft: false, handsEnabled, settings.HandsGain,
            _rightHandPresence, _rightHandFilter, minCutoff, beta, bypassFilter, filterDelta, isTrackingLost);

        bool hasAny = spineWeight > 1e-4f
            || leftArm.UpperArmWeight > 1e-4f || leftArm.ForearmWeight > 1e-4f || leftArm.WristWeight > 1e-4f
            || rightArm.UpperArmWeight > 1e-4f || rightArm.ForearmWeight > 1e-4f || rightArm.WristWeight > 1e-4f
            || leftHandOut.Weight > 1e-4f || rightHandOut.Weight > 1e-4f;

        return new BodyPoseOutput(
            hasAny,
            spineWeight,
            filteredSpine,
            leftArm,
            rightArm,
            leftHandOut,
            rightHandOut);
    }

    private bool TrySolveSpine(
        ReadOnlySpan<PoseLandmark3D> lm,
        float bodyGain,
        bool isCalibrating,
        out Quaternion spineDelta)
    {
        spineDelta = Quaternion.Identity;
        PoseLandmark3D shL = lm[11];
        PoseLandmark3D shR = lm[12];
        if (shL.Visibility < MinVisibilityUpper || shR.Visibility < MinVisibilityUpper)
        {
            return false;
        }

        Vector3 pL = MpToFfxiv(shL.Position);
        Vector3 pR = MpToFfxiv(shR.Position);
        if (!TryNormalize(pL - pR, out Vector3 shoulderVec))
        {
            return false;
        }

        float rawYaw = MathF.Atan2(-shoulderVec.Z, shoulderVec.X);
        float horiz = MathF.Sqrt((shoulderVec.X * shoulderVec.X) + (shoulderVec.Z * shoulderVec.Z));
        float rawRoll = MathF.Atan2(shoulderVec.Y, horiz);

        float rawPitch = 0f;
        PoseLandmark3D hipL = lm[23];
        PoseLandmark3D hipR = lm[24];
        float minHipVis = MathF.Min(hipL.Visibility, hipR.Visibility);
        if (minHipVis > HipPitchVisStart)
        {
            float pitchBlend = Math.Clamp((minHipVis - HipPitchVisStart) / (HipPitchVisFull - HipPitchVisStart), 0f, 1f);
            Vector3 shoulderMid = (pL + pR) * 0.5f;
            Vector3 hipMid = (MpToFfxiv(hipL.Position) + MpToFfxiv(hipR.Position)) * 0.5f;
            if (TryNormalize(shoulderMid - hipMid, out Vector3 upVec))
            {
                Vector3 upUnYawed = Vector3.Transform(upVec, Quaternion.CreateFromAxisAngle(Vector3.UnitY, -rawYaw));
                rawPitch = MathF.Atan2(upUnYawed.Z, upUnYawed.Y) * pitchBlend;
            }
        }

        if (isCalibrating)
        {
            _calibPitchSum += rawPitch;
            _calibYawSum += rawYaw;
            _calibRollSum += rawRoll;
            _calibSampleCount++;
        }

        float pitchOffset = _hasSpineCalibration ? _neutralSpinePitch : 0f;
        float yawOffset = _hasSpineCalibration ? _neutralSpineYaw : 0f;
        float rollOffset = _hasSpineCalibration ? _neutralSpineRoll : 0f;

        float pitch = Math.Clamp((rawPitch - pitchOffset) * bodyGain, SpinePitchMinRad, SpinePitchMaxRad);
        float yaw = Math.Clamp((rawYaw - yawOffset) * bodyGain, -SpineYawMaxRad, SpineYawMaxRad);
        float roll = Math.Clamp((rawRoll - rollOffset) * bodyGain, -SpineRollMaxRad, SpineRollMaxRad);

        spineDelta = EnsurePositiveW(SanitizeQuaternion(Quaternion.CreateFromYawPitchRoll(yaw, pitch, roll)));
        return true;
    }

    private ArmPoseTarget SolveArmChannel(
        BodyPoseFrame? pose,
        HandLandmarksFrame? hand,
        bool isLeft,
        bool armsEnabled,
        bool handsEnabled,
        float bodyGain,
        PresenceChannel upperPresence,
        PresenceChannel forearmPresence,
        PresenceChannel wristPresence,
        ArmFilter filter,
        float minCutoff,
        float beta,
        bool bypassFilter,
        float filterDelta,
        bool isTrackingLost)
    {
        bool upperVisible = false;
        bool forearmVisible = false;
        bool wristVisible = false;
        Quaternion rawClav = Quaternion.Identity;
        Quaternion rawUpper = Quaternion.Identity;
        Quaternion rawForearm = Quaternion.Identity;
        Quaternion rawWrist = Quaternion.Identity;

        if (armsEnabled && pose is not null)
        {
            ReadOnlySpan<PoseLandmark3D> lm = pose.Landmarks;
            int shIdx = isLeft ? 11 : 12;
            int elIdx = isLeft ? 13 : 14;
            int wrIdx = isLeft ? 15 : 16;

            PoseLandmark3D sh = lm[shIdx];
            PoseLandmark3D el = lm[elIdx];
            PoseLandmark3D wr = lm[wrIdx];

            if (sh.Visibility >= MinVisibilityUpper && el.Visibility >= MinVisibilityUpper)
            {
                Vector3 pSh = MpToFfxiv(sh.Position);
                Vector3 pEl = MpToFfxiv(el.Position);
                if (TryNormalize(pEl - pSh, out Vector3 dirUpper))
                {
                    upperVisible = true;
                    float sideSign = isLeft ? 1f : -1f;
                    Vector3 canonDir = new(sideSign, 0f, 0f);
                    Quaternion swingOnly = FromToRotation(canonDir, dirUpper);
                    Vector3 fallbackUp = Vector3.Transform(Vector3.UnitY, swingOnly);

                    bool hasForearmDir = false;
                    Vector3 dirForearm = Vector3.Zero;
                    if (wr.Visibility >= MinVisibilityForearm)
                    {
                        Vector3 pWr = MpToFfxiv(wr.Position);
                        hasForearmDir = TryNormalize(pWr - pEl, out dirForearm);
                    }

                    Vector3 upperUp = fallbackUp;
                    if (hasForearmDir)
                    {
                        Vector3 cross = Vector3.Cross(dirUpper, dirForearm);
                        float sinBend = cross.Length();
                        if (sinBend > 0.20f)
                        {
                            Vector3 poleUp = (isLeft ? -cross : cross) / sinBend;
                            if (Vector3.Dot(poleUp, fallbackUp) < 0f)
                            {
                                // Keep pole hemisphere continuous on extreme bends.
                                poleUp = Vector3.Lerp(fallbackUp, poleUp, 0.5f);
                            }

                            float blend = SmoothStep(0.20f, 0.55f, sinBend);
                            if (TryNormalize(Vector3.Lerp(fallbackUp, poleUp, blend), out Vector3 blendedUp))
                            {
                                upperUp = blendedUp;
                            }
                        }
                    }

                    rawUpper = BuildLimbBasis(dirUpper, upperUp, isLeft);
                    rawUpper = ClampAxialTwist(swingOnly, rawUpper, dirUpper, HumeralTwistMaxRad);

                    float clavRoll = sideSign * Math.Clamp(dirUpper.Y, 0f, 1f) * ClavicleRollMaxRad * bodyGain;
                    float clavYaw = -sideSign * Math.Clamp(dirUpper.Z, 0f, 1f) * ClavicleYawMaxRad * bodyGain;
                    rawClav = EnsurePositiveW(SanitizeQuaternion(Quaternion.CreateFromYawPitchRoll(clavYaw, 0f, clavRoll)));

                    if (hasForearmDir)
                    {
                        forearmVisible = true;
                        rawForearm = EnsurePositiveW(SanitizeQuaternion(FromToRotation(dirUpper, dirForearm) * rawUpper));

                        if (handsEnabled && hand is not null && TryComputeHandFrame(hand.Landmarks, isLeft, out Vector3 handOut, out Vector3 palmBack))
                        {
                            Vector3 baseForearmUp = Vector3.Transform(Vector3.UnitY, rawForearm);
                            float twist = SignedAngleAroundAxis(baseForearmUp, palmBack, dirForearm);
                            if (float.IsFinite(twist))
                            {
                                float clampedTwist = Math.Clamp(twist, -ForearmTwistMaxRad, ForearmTwistMaxRad) * ForearmTwistShare;
                                rawForearm = EnsurePositiveW(SanitizeQuaternion(Quaternion.CreateFromAxisAngle(dirForearm, clampedTwist) * rawForearm));
                            }

                            wristVisible = true;
                            rawWrist = BuildLimbBasis(handOut, palmBack, isLeft);
                            rawWrist = ClampRelativeAngle(rawForearm, rawWrist, WristMaxDeviationRad);
                        }
                    }
                }
            }
        }

        float wUpper = upperPresence.Step(upperVisible, filterDelta, isTrackingLost);
        float wForearm = forearmPresence.Step(forearmVisible, filterDelta, isTrackingLost);
        float wWrist = wristPresence.Step(wristVisible, filterDelta, isTrackingLost);

        Quaternion fClav = upperVisible
            ? (bypassFilter ? filter.Clav.Bypass(rawClav) : filter.Clav.Filter(rawClav, minCutoff, beta, DefaultDCutoff, filterDelta))
            : filter.Clav.LastOrIdentity;
        Quaternion fUpper = upperVisible
            ? (bypassFilter ? filter.Upper.Bypass(rawUpper) : filter.Upper.Filter(rawUpper, minCutoff, beta, DefaultDCutoff, filterDelta))
            : filter.Upper.LastOrIdentity;
        Quaternion fForearm = forearmVisible
            ? (bypassFilter ? filter.Forearm.Bypass(rawForearm) : filter.Forearm.Filter(rawForearm, minCutoff, beta, DefaultDCutoff, filterDelta))
            : filter.Forearm.LastOrIdentity;
        Quaternion fWrist = wristVisible
            ? (bypassFilter ? filter.Wrist.Bypass(rawWrist) : filter.Wrist.Filter(rawWrist, minCutoff, beta, DefaultDCutoff, filterDelta))
            : filter.Wrist.LastOrIdentity;

        return new ArmPoseTarget(wUpper, fClav, fUpper, wForearm, fForearm, wWrist, fWrist);
    }

    private HandPoseTarget SolveHandChannel(
        HandLandmarksFrame? hand,
        bool isLeft,
        bool handsEnabled,
        float handsGain,
        PresenceChannel presence,
        HandFilter filter,
        float minCutoff,
        float beta,
        bool bypassFilter,
        float filterDelta,
        bool isTrackingLost)
    {
        bool visible = false;
        HandPoseTarget raw = HandPoseTarget.Empty;

        if (handsEnabled && hand is not null)
        {
            visible = TrySolveHandFingers(hand.Landmarks, isLeft, handsGain, out raw);
        }

        float weight = presence.Step(visible, filterDelta, isTrackingLost);
        if (!visible)
        {
            return filter.Last with { Weight = weight };
        }

        HandPoseTarget filtered = bypassFilter
            ? filter.Bypass(raw)
            : filter.Filter(raw, minCutoff, beta, DefaultDCutoff, filterDelta);
        return filtered with { Weight = weight };
    }

    private static bool TrySolveHandFingers(
        ReadOnlySpan<Vector3> mpLm,
        bool isLeft,
        float handsGain,
        out HandPoseTarget target)
    {
        target = HandPoseTarget.Empty;
        Span<Vector3> lm = stackalloc Vector3[HandLandmarksFrame.LandmarkCount];
        for (int i = 0; i < HandLandmarksFrame.LandmarkCount; i++)
        {
            lm[i] = MpToFfxiv(mpLm[i]);
        }

        if (!TryNormalize(lm[9] - lm[0], out Vector3 uOut))
        {
            return false;
        }

        Vector3 radial = lm[5] - lm[17];
        Vector3 rawBack = isLeft ? Vector3.Cross(radial, uOut) : Vector3.Cross(uOut, radial);
        if (!TryNormalize(rawBack, out Vector3 uBack))
        {
            return false;
        }

        Vector3 rawThumb = isLeft ? Vector3.Cross(uOut, uBack) : Vector3.Cross(uBack, uOut);
        if (!TryNormalize(rawThumb, out Vector3 uThumb))
        {
            return false;
        }

        FingerCurlTarget index = SolveFinger(lm, 5, 6, 7, 8, uOut, uBack, uThumb, IndexRestFanRad, handsGain);
        FingerCurlTarget middle = SolveFinger(lm, 9, 10, 11, 12, uOut, uBack, uThumb, MiddleRestFanRad, handsGain);
        FingerCurlTarget ring = SolveFinger(lm, 13, 14, 15, 16, uOut, uBack, uThumb, RingRestFanRad, handsGain);
        FingerCurlTarget pinky = SolveFinger(lm, 17, 18, 19, 20, uOut, uBack, uThumb, PinkyRestFanRad, handsGain);

        Vector3 thumbDir = RestThumbDirInPalm;
        if (TryNormalize(lm[3] - lm[1], out Vector3 t1))
        {
            Vector3 measuredPalm = new(Vector3.Dot(t1, uOut), Vector3.Dot(t1, uBack), Vector3.Dot(t1, uThumb));
            if (TryNormalize(measuredPalm, out Vector3 measuredNorm))
            {
                Vector3 clamped = ClampDirectionAngle(RestThumbDirInPalm, measuredNorm, ThumbMaxDeviationRad);
                Vector3 scaled = Vector3.Lerp(RestThumbDirInPalm, clamped, Math.Clamp(handsGain, 0f, 1.5f));
                if (TryNormalize(scaled, out Vector3 scaledNorm))
                {
                    thumbDir = ClampDirectionAngle(RestThumbDirInPalm, scaledNorm, ThumbMaxDeviationRad);
                }
            }
        }

        float thumbDistalCurl = 0f;
        if (TryNormalize(lm[3] - lm[2], out Vector3 thProx) && TryNormalize(lm[4] - lm[3], out Vector3 thDist))
        {
            thumbDistalCurl = Math.Clamp(AngleBetween(thProx, thDist) * handsGain, 0f, DipCurlMaxRad);
        }

        target = new HandPoseTarget(1f, thumbDir, thumbDistalCurl, index, middle, ring, pinky);
        return true;
    }

    private static FingerCurlTarget SolveFinger(
        ReadOnlySpan<Vector3> lm,
        int mcpIdx,
        int pipIdx,
        int dipIdx,
        int tipIdx,
        Vector3 uOut,
        Vector3 uBack,
        Vector3 uThumb,
        float restFanOffsetRad,
        float handsGain)
    {
        if (!TryNormalize(lm[pipIdx] - lm[mcpIdx], out Vector3 v1))
        {
            return FingerCurlTarget.Zero;
        }

        float out1 = Vector3.Dot(v1, uOut);
        float back1 = Vector3.Dot(v1, uBack);
        float thumb1 = Vector3.Dot(v1, uThumb);

        float mcpCurl = Math.Clamp(MathF.Atan2(-back1, MathF.Max(out1, 0.05f)) * handsGain, McpCurlMinRad, McpCurlMaxRad);
        float planeMag = MathF.Sqrt((out1 * out1) + (back1 * back1));
        float rawSplay = MathF.Atan2(thumb1, MathF.Max(planeMag, 1e-4f)) - restFanOffsetRad;
        float splayDamp = 1f - (0.7f * Math.Clamp(mcpCurl / (70f * DegToRad), 0f, 1f));
        float mcpSplay = Math.Clamp(rawSplay * handsGain * splayDamp, -McpSplayMaxRad, McpSplayMaxRad);

        float pipCurl = 0f;
        float dipCurl = 0f;
        bool hasV2 = TryNormalize(lm[dipIdx] - lm[pipIdx], out Vector3 v2);
        if (hasV2)
        {
            pipCurl = Math.Clamp(AngleBetween(v1, v2) * handsGain, 0f, PipCurlMaxRad);
            if (TryNormalize(lm[tipIdx] - lm[dipIdx], out Vector3 v3))
            {
                dipCurl = Math.Clamp(AngleBetween(v2, v3) * handsGain, 0f, DipCurlMaxRad);
            }
        }

        return new FingerCurlTarget(mcpCurl, mcpSplay, pipCurl, dipCurl);
    }

    private static bool TryComputeHandFrame(ReadOnlySpan<Vector3> mpLm, bool isLeft, out Vector3 handOut, out Vector3 palmBack)
    {
        handOut = Vector3.Zero;
        palmBack = Vector3.Zero;

        Vector3 w = MpToFfxiv(mpLm[0]);
        Vector3 iMcp = MpToFfxiv(mpLm[5]);
        Vector3 mMcp = MpToFfxiv(mpLm[9]);
        Vector3 pMcp = MpToFfxiv(mpLm[17]);

        Vector3 mcpCenter = (iMcp + mMcp + pMcp) / 3f;
        if (!TryNormalize(mcpCenter - w, out handOut))
        {
            return false;
        }

        Vector3 radial = iMcp - pMcp;
        Vector3 rawBack = isLeft ? Vector3.Cross(radial, handOut) : Vector3.Cross(handOut, radial);
        return TryNormalize(rawBack, out palmBack);
    }

    private void FinalizeCalibration()
    {
        _isCalibrating = false;
        if (_calibSampleCount > 0)
        {
            double inv = 1.0 / _calibSampleCount;
            _neutralSpinePitch = (float)(_calibPitchSum * inv);
            _neutralSpineYaw = (float)(_calibYawSum * inv);
            _neutralSpineRoll = (float)(_calibRollSum * inv);
            _hasSpineCalibration = true;
        }

        _calibPitchSum = 0.0;
        _calibYawSum = 0.0;
        _calibRollSum = 0.0;
        _calibSampleCount = 0;
        ResetInterpolation();
    }

    private void ResetInterpolation()
    {
        _hasInterpStart = false;
        _hasPacketInterval = false;
        _estimatedPacketIntervalSeconds = DefaultPacketIntervalSeconds;
        _interpElapsedSeconds = 0f;
        _lastDisplayedMatchesTarget = true;
    }

    private static ArmPoseTarget MirrorArm(ArmPoseTarget src)
    {
        return new ArmPoseTarget(
            src.UpperArmWeight,
            TrackingPipeline.MirrorQuaternion(src.ClavicleDelta),
            TrackingPipeline.MirrorQuaternion(src.UpperArmModelRotation),
            src.ForearmWeight,
            TrackingPipeline.MirrorQuaternion(src.ForearmModelRotation),
            src.WristWeight,
            TrackingPipeline.MirrorQuaternion(src.WristModelRotation));
    }

    private static BodyPoseOutput InterpolateOutput(BodyPoseOutput a, BodyPoseOutput b, float t)
    {
        return new BodyPoseOutput(
            b.HasAnyActive || a.HasAnyActive,
            Lerp(a.SpineWeight, b.SpineWeight, t),
            SlerpShortest(a.SpineRotationDelta, b.SpineRotationDelta, t),
            InterpolateArm(a.LeftArm, b.LeftArm, t),
            InterpolateArm(a.RightArm, b.RightArm, t),
            InterpolateHand(a.LeftHand, b.LeftHand, t),
            InterpolateHand(a.RightHand, b.RightHand, t));
    }

    private static ArmPoseTarget InterpolateArm(ArmPoseTarget a, ArmPoseTarget b, float t)
    {
        return new ArmPoseTarget(
            Lerp(a.UpperArmWeight, b.UpperArmWeight, t),
            SlerpShortest(a.ClavicleDelta, b.ClavicleDelta, t),
            SlerpShortest(a.UpperArmModelRotation, b.UpperArmModelRotation, t),
            Lerp(a.ForearmWeight, b.ForearmWeight, t),
            SlerpShortest(a.ForearmModelRotation, b.ForearmModelRotation, t),
            Lerp(a.WristWeight, b.WristWeight, t),
            SlerpShortest(a.WristModelRotation, b.WristModelRotation, t));
    }

    private static HandPoseTarget InterpolateHand(HandPoseTarget a, HandPoseTarget b, float t)
    {
        Vector3 dir = Vector3.Lerp(a.ThumbDirInPalm, b.ThumbDirInPalm, t);
        if (!TryNormalize(dir, out dir))
        {
            dir = RestThumbDirInPalm;
        }

        return new HandPoseTarget(
            Lerp(a.Weight, b.Weight, t),
            dir,
            Lerp(a.ThumbDistalCurlRad, b.ThumbDistalCurlRad, t),
            InterpolateFinger(a.Index, b.Index, t),
            InterpolateFinger(a.Middle, b.Middle, t),
            InterpolateFinger(a.Ring, b.Ring, t),
            InterpolateFinger(a.Pinky, b.Pinky, t));
    }

    private static FingerCurlTarget InterpolateFinger(FingerCurlTarget a, FingerCurlTarget b, float t)
    {
        return new FingerCurlTarget(
            Lerp(a.McpCurlRad, b.McpCurlRad, t),
            Lerp(a.McpSplayRad, b.McpSplayRad, t),
            Lerp(a.PipCurlRad, b.PipCurlRad, t),
            Lerp(a.DipCurlRad, b.DipCurlRad, t));
    }

    private static BodyPoseOutput ScaleOutputWeights(BodyPoseOutput o, float scale)
    {
        return new BodyPoseOutput(
            o.HasAnyActive && scale > 1e-4f,
            o.SpineWeight * scale,
            o.SpineRotationDelta,
            o.LeftArm with
            {
                UpperArmWeight = o.LeftArm.UpperArmWeight * scale,
                ForearmWeight = o.LeftArm.ForearmWeight * scale,
                WristWeight = o.LeftArm.WristWeight * scale,
            },
            o.RightArm with
            {
                UpperArmWeight = o.RightArm.UpperArmWeight * scale,
                ForearmWeight = o.RightArm.ForearmWeight * scale,
                WristWeight = o.RightArm.WristWeight * scale,
            },
            o.LeftHand with { Weight = o.LeftHand.Weight * scale },
            o.RightHand with { Weight = o.RightHand.Weight * scale });
    }

    private static Quaternion ClampAxialTwist(Quaternion swingOnly, Quaternion target, Vector3 axis, float maxTwistRad)
    {
        Vector3 upRef = Vector3.Transform(Vector3.UnitY, swingOnly);
        Vector3 upTarget = Vector3.Transform(Vector3.UnitY, target);
        float twist = SignedAngleAroundAxis(upRef, upTarget, axis);
        if (!float.IsFinite(twist) || MathF.Abs(twist) <= maxTwistRad)
        {
            return target;
        }

        float clamped = Math.Clamp(twist, -maxTwistRad, maxTwistRad);
        return EnsurePositiveW(SanitizeQuaternion(Quaternion.CreateFromAxisAngle(axis, clamped) * swingOnly));
    }

    private static Quaternion ClampRelativeAngle(Quaternion reference, Quaternion target, float maxAngleRad)
    {
        Quaternion rel = SanitizeQuaternion(Quaternion.Conjugate(reference) * target);
        Vector3 rotVec = PoseDeltaSolver.QuaternionToRotationVector(rel);
        float angle = rotVec.Length();
        if (!float.IsFinite(angle) || angle <= maxAngleRad)
        {
            return target;
        }

        Quaternion clampedRel = PoseDeltaSolver.RotationVectorToQuaternion(rotVec * (maxAngleRad / angle));
        return EnsurePositiveW(SanitizeQuaternion(reference * clampedRel));
    }

    private static Vector3 ClampDirectionAngle(Vector3 restDir, Vector3 targetDir, float maxAngleRad)
    {
        float dot = Math.Clamp(Vector3.Dot(restDir, targetDir), -1f, 1f);
        float angle = MathF.Acos(dot);
        if (!float.IsFinite(angle) || angle <= maxAngleRad)
        {
            return targetDir;
        }

        Quaternion q = FromToRotation(restDir, targetDir);
        Quaternion clamped = Quaternion.Slerp(Quaternion.Identity, q, maxAngleRad / angle);
        return Vector3.Normalize(Vector3.Transform(restDir, clamped));
    }

    private static float SignedAngleAroundAxis(Vector3 from, Vector3 to, Vector3 axis)
    {
        if (!TryNormalize(axis, out Vector3 a))
        {
            return 0f;
        }

        Vector3 pFrom = from - (Vector3.Dot(from, a) * a);
        Vector3 pTo = to - (Vector3.Dot(to, a) * a);
        if (!TryNormalize(pFrom, out pFrom) || !TryNormalize(pTo, out pTo))
        {
            return 0f;
        }

        float cos = Math.Clamp(Vector3.Dot(pFrom, pTo), -1f, 1f);
        float sin = Vector3.Dot(Vector3.Cross(pFrom, pTo), a);
        return MathF.Atan2(sin, cos);
    }

    private static float AngleBetween(Vector3 a, Vector3 b)
    {
        return MathF.Acos(Math.Clamp(Vector3.Dot(a, b), -1f, 1f));
    }

    private static float SmoothStep(float edge0, float edge1, float x)
    {
        float t = Math.Clamp((x - edge0) / (edge1 - edge0), 0f, 1f);
        return t * t * (3f - (2f * t));
    }

    private static float Lerp(float a, float b, float t)
    {
        return a + ((b - a) * t);
    }

    private static Quaternion SlerpShortest(Quaternion a, Quaternion b, float t)
    {
        Quaternion target = Quaternion.Dot(a, b) < 0f
            ? new Quaternion(-b.X, -b.Y, -b.Z, -b.W)
            : b;
        return EnsurePositiveW(SanitizeQuaternion(Quaternion.Slerp(a, target, t)));
    }

    private static bool TryNormalize(Vector3 v, out Vector3 normalized)
    {
        if (!float.IsFinite(v.X) || !float.IsFinite(v.Y) || !float.IsFinite(v.Z))
        {
            normalized = Vector3.Zero;
            return false;
        }

        float lenSq = v.LengthSquared();
        if (!float.IsFinite(lenSq) || lenSq < MinVecLenSq)
        {
            normalized = Vector3.Zero;
            return false;
        }

        normalized = v / MathF.Sqrt(lenSq);
        return true;
    }

    private static Quaternion MatrixToQuaternion(Vector3 col0, Vector3 col1, Vector3 col2)
    {
        float m00 = col0.X, m10 = col0.Y, m20 = col0.Z;
        float m01 = col1.X, m11 = col1.Y, m21 = col1.Z;
        float m02 = col2.X, m12 = col2.Y, m22 = col2.Z;

        float trace = m00 + m11 + m22;
        float x, y, z, w;
        if (trace > 0f)
        {
            float s = MathF.Sqrt(trace + 1f) * 2f;
            w = 0.25f * s;
            x = (m21 - m12) / s;
            y = (m02 - m20) / s;
            z = (m10 - m01) / s;
        }
        else if (m00 > m11 && m00 > m22)
        {
            float s = MathF.Sqrt(1f + m00 - m11 - m22) * 2f;
            w = (m21 - m12) / s;
            x = 0.25f * s;
            y = (m01 + m10) / s;
            z = (m02 + m20) / s;
        }
        else if (m11 > m22)
        {
            float s = MathF.Sqrt(1f + m11 - m00 - m22) * 2f;
            w = (m02 - m20) / s;
            x = (m01 + m10) / s;
            y = 0.25f * s;
            z = (m12 + m21) / s;
        }
        else
        {
            float s = MathF.Sqrt(1f + m22 - m00 - m11) * 2f;
            w = (m10 - m01) / s;
            x = (m02 + m20) / s;
            y = (m12 + m21) / s;
            z = 0.25f * s;
        }

        return EnsurePositiveW(SanitizeQuaternion(new Quaternion(x, y, z, w)));
    }

    private static Quaternion SanitizeQuaternion(Quaternion q)
    {
        if (!float.IsFinite(q.X) || !float.IsFinite(q.Y) || !float.IsFinite(q.Z) || !float.IsFinite(q.W))
        {
            return Quaternion.Identity;
        }

        float lenSq = q.LengthSquared();
        if (!float.IsFinite(lenSq) || lenSq < QuaternionEpsilonSq)
        {
            return Quaternion.Identity;
        }

        return Quaternion.Normalize(q);
    }

    private static Quaternion EnsurePositiveW(Quaternion q)
    {
        return q.W < 0f ? new Quaternion(-q.X, -q.Y, -q.Z, -q.W) : q;
    }

    private sealed class PresenceChannel
    {
        private float _weight;
        private float _missingSeconds;

        public float Step(bool visible, float dt, bool isTrackingLost)
        {
            if (visible && !isTrackingLost)
            {
                _missingSeconds = 0f;
                _weight = Math.Clamp(_weight + (dt / RampUpSeconds), 0f, 1f);
            }
            else if (isTrackingLost)
            {
                _missingSeconds = GraceHoldSeconds;
            }
            else
            {
                _missingSeconds += dt;
                if (_missingSeconds > GraceHoldSeconds)
                {
                    _weight = Math.Clamp(_weight - (dt / RampDownSeconds), 0f, 1f);
                }
            }

            return _weight;
        }

        public void Reset()
        {
            _weight = 0f;
            _missingSeconds = 0f;
        }
    }

    private sealed class QuatFilter
    {
        private readonly OneEuroFilter _x = new(MaxMinCutoff, MaxBeta, DefaultDCutoff);
        private readonly OneEuroFilter _y = new(MaxMinCutoff, MaxBeta, DefaultDCutoff);
        private readonly OneEuroFilter _z = new(MaxMinCutoff, MaxBeta, DefaultDCutoff);
        private readonly OneEuroFilter _w = new(MaxMinCutoff, MaxBeta, DefaultDCutoff);
        private bool _hasPrev;
        private Quaternion _prev = Quaternion.Identity;

        public Quaternion LastOrIdentity => _prev;

        public Quaternion Bypass(Quaternion value)
        {
            Quaternion q = EnsurePositiveW(SanitizeQuaternion(value));
            _x.Seed(q.X);
            _y.Seed(q.Y);
            _z.Seed(q.Z);
            _w.Seed(q.W);
            _prev = q;
            _hasPrev = true;
            return q;
        }

        public Quaternion Filter(Quaternion value, float minCutoff, float beta, float dCutoff, float dt)
        {
            Quaternion q = SanitizeQuaternion(value);
            if (_hasPrev && Quaternion.Dot(q, _prev) < 0f)
            {
                q = new Quaternion(-q.X, -q.Y, -q.Z, -q.W);
            }

            SetParams(_x, minCutoff, beta, dCutoff);
            SetParams(_y, minCutoff, beta, dCutoff);
            SetParams(_z, minCutoff, beta, dCutoff);
            SetParams(_w, minCutoff, beta, dCutoff);

            var filtered = new Quaternion(
                _x.Filter(q.X, dt),
                _y.Filter(q.Y, dt),
                _z.Filter(q.Z, dt),
                _w.Filter(q.W, dt));
            filtered = EnsurePositiveW(SanitizeQuaternion(filtered));
            _prev = filtered;
            _hasPrev = true;
            return filtered;
        }

        public void Reset()
        {
            _x.Reset();
            _y.Reset();
            _z.Reset();
            _w.Reset();
            _prev = Quaternion.Identity;
            _hasPrev = false;
        }
    }

    private sealed class ArmFilter
    {
        public QuatFilter Clav { get; } = new();

        public QuatFilter Upper { get; } = new();

        public QuatFilter Forearm { get; } = new();

        public QuatFilter Wrist { get; } = new();

        public void Reset()
        {
            Clav.Reset();
            Upper.Reset();
            Forearm.Reset();
            Wrist.Reset();
        }
    }

    private sealed class FingerFilter
    {
        private readonly OneEuroFilter _mcpCurl = new(MaxMinCutoff, MaxBeta, DefaultDCutoff);
        private readonly OneEuroFilter _mcpSplay = new(MaxMinCutoff, MaxBeta, DefaultDCutoff);
        private readonly OneEuroFilter _pipCurl = new(MaxMinCutoff, MaxBeta, DefaultDCutoff);
        private readonly OneEuroFilter _dipCurl = new(MaxMinCutoff, MaxBeta, DefaultDCutoff);

        public FingerCurlTarget Bypass(FingerCurlTarget t)
        {
            _mcpCurl.Seed(t.McpCurlRad);
            _mcpSplay.Seed(t.McpSplayRad);
            _pipCurl.Seed(t.PipCurlRad);
            _dipCurl.Seed(t.DipCurlRad);
            return t;
        }

        public FingerCurlTarget Filter(FingerCurlTarget t, float minCutoff, float beta, float dCutoff, float dt)
        {
            SetParams(_mcpCurl, minCutoff, beta, dCutoff);
            SetParams(_mcpSplay, minCutoff, beta, dCutoff);
            SetParams(_pipCurl, minCutoff, beta, dCutoff);
            SetParams(_dipCurl, minCutoff, beta, dCutoff);
            return new FingerCurlTarget(
                _mcpCurl.Filter(t.McpCurlRad, dt),
                _mcpSplay.Filter(t.McpSplayRad, dt),
                _pipCurl.Filter(t.PipCurlRad, dt),
                _dipCurl.Filter(t.DipCurlRad, dt));
        }

        public void Reset()
        {
            _mcpCurl.Reset();
            _mcpSplay.Reset();
            _pipCurl.Reset();
            _dipCurl.Reset();
        }
    }

    private sealed class HandFilter
    {
        private readonly OneEuroFilter _thumbX = new(MaxMinCutoff, MaxBeta, DefaultDCutoff);
        private readonly OneEuroFilter _thumbY = new(MaxMinCutoff, MaxBeta, DefaultDCutoff);
        private readonly OneEuroFilter _thumbZ = new(MaxMinCutoff, MaxBeta, DefaultDCutoff);
        private readonly OneEuroFilter _thumbDistal = new(MaxMinCutoff, MaxBeta, DefaultDCutoff);
        private readonly FingerFilter _index = new();
        private readonly FingerFilter _middle = new();
        private readonly FingerFilter _ring = new();
        private readonly FingerFilter _pinky = new();

        public HandPoseTarget Last { get; private set; } = HandPoseTarget.Empty;

        public HandPoseTarget Bypass(HandPoseTarget t)
        {
            _thumbX.Seed(t.ThumbDirInPalm.X);
            _thumbY.Seed(t.ThumbDirInPalm.Y);
            _thumbZ.Seed(t.ThumbDirInPalm.Z);
            _thumbDistal.Seed(t.ThumbDistalCurlRad);
            var outTarget = new HandPoseTarget(
                t.Weight,
                t.ThumbDirInPalm,
                t.ThumbDistalCurlRad,
                _index.Bypass(t.Index),
                _middle.Bypass(t.Middle),
                _ring.Bypass(t.Ring),
                _pinky.Bypass(t.Pinky));
            Last = outTarget;
            return outTarget;
        }

        public HandPoseTarget Filter(HandPoseTarget t, float minCutoff, float beta, float dCutoff, float dt)
        {
            SetParams(_thumbX, minCutoff, beta, dCutoff);
            SetParams(_thumbY, minCutoff, beta, dCutoff);
            SetParams(_thumbZ, minCutoff, beta, dCutoff);
            SetParams(_thumbDistal, minCutoff, beta, dCutoff);

            var dir = new Vector3(
                _thumbX.Filter(t.ThumbDirInPalm.X, dt),
                _thumbY.Filter(t.ThumbDirInPalm.Y, dt),
                _thumbZ.Filter(t.ThumbDirInPalm.Z, dt));
            if (!TryNormalize(dir, out dir))
            {
                dir = RestThumbDirInPalm;
            }

            var outTarget = new HandPoseTarget(
                t.Weight,
                dir,
                _thumbDistal.Filter(t.ThumbDistalCurlRad, dt),
                _index.Filter(t.Index, minCutoff, beta, dCutoff, dt),
                _middle.Filter(t.Middle, minCutoff, beta, dCutoff, dt),
                _ring.Filter(t.Ring, minCutoff, beta, dCutoff, dt),
                _pinky.Filter(t.Pinky, minCutoff, beta, dCutoff, dt));
            Last = outTarget;
            return outTarget;
        }

        public void Reset()
        {
            _thumbX.Reset();
            _thumbY.Reset();
            _thumbZ.Reset();
            _thumbDistal.Reset();
            _index.Reset();
            _middle.Reset();
            _ring.Reset();
            _pinky.Reset();
            Last = HandPoseTarget.Empty;
        }
    }

    private static void SetParams(OneEuroFilter filter, float minCutoff, float beta, float dCutoff)
    {
        filter.MinCutoff = minCutoff;
        filter.Beta = beta;
        filter.DCutoff = dCutoff;
    }
}
