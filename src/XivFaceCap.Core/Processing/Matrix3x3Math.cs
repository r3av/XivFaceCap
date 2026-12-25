using System.Numerics;

namespace XivFaceCap.Core.Processing;

/// <summary>
/// Pure-BCL small-matrix linear algebra helpers (ridge regression and Horn's weighted 3D similarity fit)
/// supporting Posegraph-style geometric face rigging with zero third-party dependencies.
/// </summary>
public static class Matrix3x3Math
{
    private const int JacobiMaxSweeps = 50;
    private const double JacobiEpsilon = 1e-15;
    private const double PivotEpsilon = 1e-14;

    /// <summary>
    /// Solves the 3x3 linear system <c>A * X = B</c> using double-precision Gaussian elimination with partial pivoting.
    /// Matrices are stored row-major with length 9.
    /// </summary>
    public static bool SolveLinear3x3(ReadOnlySpan<double> aRowMajor9, ReadOnlySpan<double> bRowMajor9, Span<float> xRowMajor9)
    {
        if (aRowMajor9.Length != 9)
        {
            throw new ArgumentException($"Expected length 9, got {aRowMajor9.Length}.", nameof(aRowMajor9));
        }

        if (bRowMajor9.Length != 9)
        {
            throw new ArgumentException($"Expected length 9, got {bRowMajor9.Length}.", nameof(bRowMajor9));
        }

        if (xRowMajor9.Length != 9)
        {
            throw new ArgumentException($"Expected length 9, got {xRowMajor9.Length}.", nameof(xRowMajor9));
        }

        Span<double> aug = stackalloc double[18]; // 3 rows x 6 cols
        for (int r = 0; r < 3; r++)
        {
            int srcRow = r * 3;
            int dstRow = r * 6;
            aug[dstRow] = aRowMajor9[srcRow];
            aug[dstRow + 1] = aRowMajor9[srcRow + 1];
            aug[dstRow + 2] = aRowMajor9[srcRow + 2];
            aug[dstRow + 3] = bRowMajor9[srcRow];
            aug[dstRow + 4] = bRowMajor9[srcRow + 1];
            aug[dstRow + 5] = bRowMajor9[srcRow + 2];
        }

        for (int col = 0; col < 3; col++)
        {
            int pivotRow = col;
            double bestAbs = Math.Abs(aug[(col * 6) + col]);
            for (int r = col + 1; r < 3; r++)
            {
                double abs = Math.Abs(aug[(r * 6) + col]);
                if (abs > bestAbs)
                {
                    bestAbs = abs;
                    pivotRow = r;
                }
            }

            if (!double.IsFinite(bestAbs) || bestAbs < PivotEpsilon)
            {
                xRowMajor9.Clear();
                return false;
            }

            if (pivotRow != col)
            {
                int rowA = col * 6;
                int rowB = pivotRow * 6;
                for (int c = col; c < 6; c++)
                {
                    (aug[rowA + c], aug[rowB + c]) = (aug[rowB + c], aug[rowA + c]);
                }
            }

            double pivotVal = aug[(col * 6) + col];
            double invPivot = 1.0 / pivotVal;
            int colRowOffset = col * 6;
            for (int c = col; c < 6; c++)
            {
                aug[colRowOffset + c] *= invPivot;
            }

            for (int r = 0; r < 3; r++)
            {
                if (r == col)
                {
                    continue;
                }

                int rowOffset = r * 6;
                double factor = aug[rowOffset + col];
                if (factor == 0.0)
                {
                    continue;
                }

                for (int c = col; c < 6; c++)
                {
                    aug[rowOffset + c] -= factor * aug[colRowOffset + c];
                }
            }
        }

        for (int r = 0; r < 3; r++)
        {
            int dstRow = r * 3;
            int srcRow = (r * 6) + 3;
            double x0 = aug[srcRow];
            double x1 = aug[srcRow + 1];
            double x2 = aug[srcRow + 2];
            if (!double.IsFinite(x0) || !double.IsFinite(x1) || !double.IsFinite(x2))
            {
                xRowMajor9.Clear();
                return false;
            }

            xRowMajor9[dstRow] = (float)x0;
            xRowMajor9[dstRow + 1] = (float)x1;
            xRowMajor9[dstRow + 2] = (float)x2;
        }

        return true;
    }

    /// <summary>
    /// Computes row-vector product <c>v @ M</c> for a 3x3 row-major matrix <paramref name="mRowMajor9"/>.
    /// </summary>
    public static Vector3 MultiplyRowVector3x3(Vector3 v, ReadOnlySpan<float> mRowMajor9)
    {
        return new Vector3(
            (v.X * mRowMajor9[0]) + (v.Y * mRowMajor9[3]) + (v.Z * mRowMajor9[6]),
            (v.X * mRowMajor9[1]) + (v.Y * mRowMajor9[4]) + (v.Z * mRowMajor9[7]),
            (v.X * mRowMajor9[2]) + (v.Y * mRowMajor9[5]) + (v.Z * mRowMajor9[8]));
    }

    /// <summary>
    /// Fits a weighted proper 3D similarity transform (<c>det(R) = +1</c>, uniform positive scale)
    /// minimizing <c>sum_i w_i * ||dst_i - (scale * R * (src_i - srcMean) + dstMean)||^2</c>
    /// using Horn's 1987 quaternion method and Jacobi symmetric eigendecomposition.
    /// Handles coplanar anchor sets (e.g., 2 eyes + 2 mouth corners) without reflection ambiguity.
    /// </summary>
    public static bool FitSimilarityTransform(
        ReadOnlySpan<Vector3> src,
        ReadOnlySpan<Vector3> dst,
        ReadOnlySpan<float> weights,
        out Quaternion rotation,
        out float scale,
        out Vector3 srcMean,
        out Vector3 dstMean)
    {
        rotation = Quaternion.Identity;
        scale = 1.0f;
        srcMean = Vector3.Zero;
        dstMean = Vector3.Zero;

        int count = src.Length;
        if (count < 3 || dst.Length != count || (!weights.IsEmpty && weights.Length != count))
        {
            return false;
        }

        double weightSum = 0.0;
        double mx = 0.0;
        double my = 0.0;
        double mz = 0.0;
        double dx = 0.0;
        double dy = 0.0;
        double dz = 0.0;

        for (int i = 0; i < count; i++)
        {
            double w = weights.IsEmpty ? 1.0 : weights[i];
            if (!double.IsFinite(w) || w <= 0.0)
            {
                continue;
            }

            Vector3 s = src[i];
            Vector3 d = dst[i];
            if (!IsFinite(s) || !IsFinite(d))
            {
                return false;
            }

            weightSum += w;
            mx += w * s.X;
            my += w * s.Y;
            mz += w * s.Z;
            dx += w * d.X;
            dy += w * d.Y;
            dz += w * d.Z;
        }

        if (weightSum <= PivotEpsilon)
        {
            return false;
        }

        double invW = 1.0 / weightSum;
        mx *= invW;
        my *= invW;
        mz *= invW;
        dx *= invW;
        dy *= invW;
        dz *= invW;

        srcMean = new Vector3((float)mx, (float)my, (float)mz);
        dstMean = new Vector3((float)dx, (float)dy, (float)dz);

        double sxx = 0.0, sxy = 0.0, sxz = 0.0;
        double syx = 0.0, syy = 0.0, syz = 0.0;
        double szx = 0.0, szy = 0.0, szz = 0.0;
        double srcVariance = 0.0;

        for (int i = 0; i < count; i++)
        {
            double w = weights.IsEmpty ? 1.0 : weights[i];
            if (!double.IsFinite(w) || w <= 0.0)
            {
                continue;
            }

            double ax = src[i].X - mx;
            double ay = src[i].Y - my;
            double az = src[i].Z - mz;

            double bx = dst[i].X - dx;
            double by = dst[i].Y - dy;
            double bz = dst[i].Z - dz;

            srcVariance += w * ((ax * ax) + (ay * ay) + (az * az));

            sxx += w * ax * bx;
            sxy += w * ax * by;
            sxz += w * ax * bz;
            syx += w * ay * bx;
            syy += w * ay * by;
            syz += w * ay * bz;
            szx += w * az * bx;
            szy += w * az * by;
            szz += w * az * bz;
        }

        if (srcVariance <= PivotEpsilon)
        {
            return false;
        }

        // Horn 1987 symmetric 4x4 matrix ordered [w, x, y, z].
        Span<double> nMat = stackalloc double[16];
        nMat[0] = sxx + syy + szz;
        nMat[1] = syz - szy;
        nMat[2] = szx - sxz;
        nMat[3] = sxy - syx;

        nMat[4] = nMat[1];
        nMat[5] = sxx - syy - szz;
        nMat[6] = sxy + syx;
        nMat[7] = szx + sxz;

        nMat[8] = nMat[2];
        nMat[9] = nMat[6];
        nMat[10] = -sxx + syy - szz;
        nMat[11] = syz + szy;

        nMat[12] = nMat[3];
        nMat[13] = nMat[7];
        nMat[14] = nMat[11];
        nMat[15] = -sxx - syy + szz;

        Span<double> eigenVecs = stackalloc double[16];
        JacobiEigen4x4(nMat, eigenVecs);

        int maxIdx = 0;
        double maxVal = nMat[0];
        for (int i = 1; i < 4; i++)
        {
            double diag = nMat[(i * 4) + i];
            if (diag > maxVal)
            {
                maxVal = diag;
                maxIdx = i;
            }
        }

        double qw = eigenVecs[maxIdx];
        double qx = eigenVecs[4 + maxIdx];
        double qy = eigenVecs[8 + maxIdx];
        double qz = eigenVecs[12 + maxIdx];
        double qNorm = Math.Sqrt((qw * qw) + (qx * qx) + (qy * qy) + (qz * qz));
        if (!double.IsFinite(qNorm) || qNorm < PivotEpsilon)
        {
            return false;
        }

        if (qw < 0.0)
        {
            qNorm = -qNorm;
        }

        Quaternion fitRot = Quaternion.Normalize(new Quaternion(
            (float)(qx / qNorm),
            (float)(qy / qNorm),
            (float)(qz / qNorm),
            (float)(qw / qNorm)));

        double crossDot = 0.0;
        for (int i = 0; i < count; i++)
        {
            double w = weights.IsEmpty ? 1.0 : weights[i];
            if (!double.IsFinite(w) || w <= 0.0)
            {
                continue;
            }

            Vector3 a = new((float)(src[i].X - mx), (float)(src[i].Y - my), (float)(src[i].Z - mz));
            Vector3 b = new((float)(dst[i].X - dx), (float)(dst[i].Y - dy), (float)(dst[i].Z - dz));
            Vector3 ra = Vector3.Transform(a, fitRot);
            crossDot += w * Vector3.Dot(b, ra);
        }

        double fitScale = crossDot / srcVariance;
        if (!double.IsFinite(fitScale) || fitScale <= PivotEpsilon)
        {
            return false;
        }

        rotation = fitRot;
        scale = (float)fitScale;
        return true;
    }

    private static void JacobiEigen4x4(Span<double> a, Span<double> v)
    {
        v.Clear();
        v[0] = 1.0;
        v[5] = 1.0;
        v[10] = 1.0;
        v[15] = 1.0;

        for (int sweep = 0; sweep < JacobiMaxSweeps; sweep++)
        {
            int p = 0;
            int q = 1;
            double maxOff = 0.0;
            for (int r = 0; r < 4; r++)
            {
                for (int c = r + 1; c < 4; c++)
                {
                    double val = Math.Abs(a[(r * 4) + c]);
                    if (val > maxOff)
                    {
                        maxOff = val;
                        p = r;
                        q = c;
                    }
                }
            }

            if (maxOff <= JacobiEpsilon)
            {
                break;
            }

            double app = a[(p * 4) + p];
            double aqq = a[(q * 4) + q];
            double apq = a[(p * 4) + q];

            double tau = (aqq - app) / (2.0 * apq);
            double t = tau >= 0.0
                ? 1.0 / (tau + Math.Sqrt(1.0 + (tau * tau)))
                : -1.0 / (-tau + Math.Sqrt(1.0 + (tau * tau)));
            double cos = 1.0 / Math.Sqrt(1.0 + (t * t));
            double sin = t * cos;

            a[(p * 4) + p] = app - (t * apq);
            a[(q * 4) + q] = aqq + (t * apq);
            a[(p * 4) + q] = 0.0;
            a[(q * 4) + p] = 0.0;

            for (int k = 0; k < 4; k++)
            {
                if (k == p || k == q)
                {
                    continue;
                }

                double akp = a[(k * 4) + p];
                double akq = a[(k * 4) + q];
                double newP = (cos * akp) - (sin * akq);
                double newQ = (sin * akp) + (cos * akq);
                a[(k * 4) + p] = newP;
                a[(p * 4) + k] = newP;
                a[(k * 4) + q] = newQ;
                a[(q * 4) + k] = newQ;
            }

            for (int k = 0; k < 4; k++)
            {
                double vkp = v[(k * 4) + p];
                double vkq = v[(k * 4) + q];
                v[(k * 4) + p] = (cos * vkp) - (sin * vkq);
                v[(k * 4) + q] = (sin * vkp) + (cos * vkq);
            }
        }
    }

    private static bool IsFinite(Vector3 v)
    {
        return float.IsFinite(v.X) && float.IsFinite(v.Y) && float.IsFinite(v.Z);
    }
}
