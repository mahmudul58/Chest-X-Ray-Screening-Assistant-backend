package com.example;

import java.awt.image.BufferedImage;
import java.util.ArrayList;
import java.util.List;

/**
 * Shared Feature Extractor — Used across Train, Evaluate, Predict, and Server modules
 * to ensure that feature count and order never mismatch.
 *
 * Each image is divided into 4 grid regions (Top-Left, Top-Right, Bottom-Left, Bottom-Right).
 * For each grid, the following features are extracted:
 *   - 32-bin normalized grayscale histogram
 *   - mean, std (intensity statistics)
 *   - GLCM texture features: contrast, energy, homogeneity, correlation
 *   - edge density (Sobel gradient threshold)
 *
 * Total features = 4 grids * (32 + 2 + 4 + 1 + 10) = 196
 */
public class ImageFeatureExtractor {

    public static final int HIST_BINS = 32;      // 32 bins instead of 256 -> reduces noise
    public static final int GLCM_LEVELS = 16;     // Quantized levels for GLCM
    public static final int LBP_BINS = 10;        // Rotation-invariant uniform LBP (riu2): 0-8 ones + 1 non-uniform bin
    public static final int GRIDS = 4;
    public static final int FEATURES_PER_GRID = HIST_BINS + 2 + 4 + 1 + LBP_BINS; // 49
    public static final int TOTAL_FEATURES = GRIDS * FEATURES_PER_GRID; // 196

    /** List of ARFF/Instances attribute names, exactly matching the output order of extractFeatures() */
    public static List<String> getAttributeNames() {
        List<String> names = new ArrayList<>();
        for (int g = 1; g <= GRIDS; g++) {
            for (int b = 0; b < HIST_BINS; b++) {
                names.add("grid" + g + "_hist_" + b);
            }
            names.add("grid" + g + "_mean");
            names.add("grid" + g + "_std");
            names.add("grid" + g + "_glcm_contrast");
            names.add("grid" + g + "_glcm_energy");
            names.add("grid" + g + "_glcm_homogeneity");
            names.add("grid" + g + "_glcm_correlation");
            names.add("grid" + g + "_edge_density");
            for (int b = 0; b < LBP_BINS; b++) {
                names.add("grid" + g + "_lbp_" + b);
            }
        }
        return names;
    }

    /** Main entry point: Extracts feature vector from a BufferedImage */
    public static double[] extractFeatures(BufferedImage rawImg) {
        // RGB -> grayscale, followed by contrast normalization (histogram equalization)
        int[][] gray = toGrayscale(rawImg);
        gray = autoCropBorder(gray);
        gray = equalizeHistogram(gray);

        int h = gray.length;
        int w = gray[0].length;
        int midX = w / 2;
        int midY = h / 2;

        double[] features = new double[TOTAL_FEATURES];
        int idx = 0;

        // Bounding boxes for the 4 grid regions
        int[][] bounds = {
                {0, midX, 0, midY},       // Top-Left:    x[0, midX)  y[0, midY)
                {midX, w, 0, midY},       // Top-Right
                {0, midX, midY, h},       // Bottom-Left
                {midX, w, midY, h}        // Bottom-Right
        };

        for (int[] b : bounds) {
            double[] gridFeatures = extractGridFeatures(gray, b[0], b[1], b[2], b[3]);
            System.arraycopy(gridFeatures, 0, features, idx, gridFeatures.length);
            idx += gridFeatures.length;
        }
        return features;
    }

    private static double[] extractGridFeatures(int[][] gray, int x0, int x1, int y0, int y1) {
        int gw = x1 - x0;
        int gh = y1 - y0;
        long pixelCount = (long) gw * gh;
        if (pixelCount <= 0) return new double[FEATURES_PER_GRID];

        double[] hist = new double[HIST_BINS];
        double sum = 0, sumSq = 0;

        for (int y = y0; y < y1; y++) {
            for (int x = x0; x < x1; x++) {
                int v = gray[y][x];
                hist[v * HIST_BINS / 256]++;
                sum += v;
                sumSq += (double) v * v;
            }
        }
        for (int i = 0; i < HIST_BINS; i++) hist[i] /= pixelCount;

        double mean = sum / pixelCount;
        double variance = (sumSq / pixelCount) - (mean * mean);
        double std = Math.sqrt(Math.max(variance, 0));

        double[] glcm = computeGLCM(gray, x0, x1, y0, y1);
        double edgeDensity = computeEdgeDensity(gray, x0, x1, y0, y1);
        double[] lbp = computeLBPHistogram(gray, x0, x1, y0, y1);

        double[] out = new double[FEATURES_PER_GRID];
        int p = 0;
        System.arraycopy(hist, 0, out, p, HIST_BINS); p += HIST_BINS;
        out[p++] = mean / 255.0;      // Normalize to range [0, 1]
        out[p++] = std / 255.0;
        System.arraycopy(glcm, 0, out, p, glcm.length); p += glcm.length;
        out[p++] = edgeDensity;
        System.arraycopy(lbp, 0, out, p, lbp.length); p += lbp.length;
        return out;
    }

    // 8 neighbors for LBP_8,1 in clockwise order
    private static final int[] LBP_DX = {-1, -1, -1, 0, 1, 1, 1, 0};
    private static final int[] LBP_DY = {-1, 0, 1, 1, 1, 0, -1, -1};

    /**
     * Rotation-Invariant Uniform LBP (riu2) histogram — Captures finer-grained
     * micro-texture compared to GLCM (e.g., small opacity/consolidation patterns in lung tissue).
     * 10 bins: bin 0-8 = uniform patterns (based on number of set bits "1"), bin 9 = non-uniform.
     */
    private static double[] computeLBPHistogram(int[][] gray, int x0, int x1, int y0, int y1) {
        double[] hist = new double[LBP_BINS];
        int h = gray.length, w = gray[0].length;
        long count = 0;

        int yStart = Math.max(y0, 1), yEnd = Math.min(y1, h - 1);
        int xStart = Math.max(x0, 1), xEnd = Math.min(x1, w - 1);

        for (int y = yStart; y < yEnd; y++) {
            for (int x = xStart; x < xEnd; x++) {
                int center = gray[y][x];
                int pattern = 0;
                for (int k = 0; k < 8; k++) {
                    int nv = gray[y + LBP_DY[k]][x + LBP_DX[k]];
                    if (nv >= center) pattern |= (1 << k);
                }
                int transitions = countCircularTransitions(pattern);
                int ones = Integer.bitCount(pattern);
                int label = (transitions <= 2) ? ones : 9; // If uniform, label by count of ones (0-8), else bin 9
                hist[label]++;
                count++;
            }
        }
        if (count > 0) {
            for (int i = 0; i < LBP_BINS; i++) hist[i] /= count;
        }
        return hist;
    }

    private static int countCircularTransitions(int pattern) {
        int transitions = 0;
        for (int i = 0; i < 8; i++) {
            int b1 = (pattern >> i) & 1;
            int b2 = (pattern >> ((i + 1) % 8)) & 1;
            if (b1 != b2) transitions++;
        }
        return transitions;
    }

    /** Extracts texture features from Gray-Level Co-occurrence Matrix (horizontal offset dx=1) */
    private static double[] computeGLCM(int[][] gray, int x0, int x1, int y0, int y1) {
        double[][] co = new double[GLCM_LEVELS][GLCM_LEVELS];
        long total = 0;

        for (int y = y0; y < y1; y++) {
            for (int x = x0; x < x1 - 1; x++) {
                int i = gray[y][x] * GLCM_LEVELS / 256;
                int j = gray[y][x + 1] * GLCM_LEVELS / 256;
                co[i][j]++;
                total++;
            }
        }
        if (total == 0) return new double[]{0, 0, 0, 0};

        for (int i = 0; i < GLCM_LEVELS; i++)
            for (int j = 0; j < GLCM_LEVELS; j++)
                co[i][j] /= total;

        double muI = 0, muJ = 0;
        for (int i = 0; i < GLCM_LEVELS; i++)
            for (int j = 0; j < GLCM_LEVELS; j++) {
                muI += i * co[i][j];
                muJ += j * co[i][j];
            }

        double sigI = 0, sigJ = 0;
        for (int i = 0; i < GLCM_LEVELS; i++)
            for (int j = 0; j < GLCM_LEVELS; j++) {
                sigI += (i - muI) * (i - muI) * co[i][j];
                sigJ += (j - muJ) * (j - muJ) * co[i][j];
            }
        sigI = Math.sqrt(sigI);
        sigJ = Math.sqrt(sigJ);

        double contrast = 0, energy = 0, homogeneity = 0, correlation = 0;
        for (int i = 0; i < GLCM_LEVELS; i++) {
            for (int j = 0; j < GLCM_LEVELS; j++) {
                double p = co[i][j];
                contrast += (i - j) * (double) (i - j) * p;
                energy += p * p;
                homogeneity += p / (1.0 + Math.abs(i - j));
                if (sigI > 1e-9 && sigJ > 1e-9) {
                    correlation += (i - muI) * (j - muJ) * p / (sigI * sigJ);
                }
            }
        }
        // Normalize so that all features remain on similar scales
        double maxContrast = (GLCM_LEVELS - 1) * (double) (GLCM_LEVELS - 1);
        return new double[]{contrast / maxContrast, energy, homogeneity, correlation};
    }

    /** Computes edge density using standard Sobel gradient magnitude (to detect opacity/consolidation) */
    private static double computeEdgeDensity(int[][] gray, int x0, int x1, int y0, int y1) {
        int edgeCount = 0;
        int total = 0;
        int threshold = 60;

        for (int y = Math.max(y0, 1); y < Math.min(y1, gray.length - 1); y++) {
            for (int x = Math.max(x0, 1); x < Math.min(x1, gray[0].length - 1); x++) {
                int gx = gray[y - 1][x + 1] + 2 * gray[y][x + 1] + gray[y + 1][x + 1]
                        - gray[y - 1][x - 1] - 2 * gray[y][x - 1] - gray[y + 1][x - 1];
                int gy = gray[y + 1][x - 1] + 2 * gray[y + 1][x] + gray[y + 1][x + 1]
                        - gray[y - 1][x - 1] - 2 * gray[y - 1][x] - gray[y - 1][x + 1];
                double mag = Math.sqrt((double) gx * gx + gy * gy);
                if (mag > threshold) edgeCount++;
                total++;
            }
        }
        return total == 0 ? 0 : (double) edgeCount / total;
    }

    private static int[][] toGrayscale(BufferedImage img) {
        int w = img.getWidth();
        int h = img.getHeight();
        int[][] gray = new int[h][w];
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                int rgb = img.getRGB(x, y);
                int r = (rgb >> 16) & 0xFF;
                int g = (rgb >> 8) & 0xFF;
                int b = rgb & 0xFF;
                gray[y][x] = (int) (0.299 * r + 0.587 * g + 0.114 * b);
            }
        }
        return gray;
    }

    /**
     * Standard auto-crop to remove uniform black/white borders around X-ray images
     * (scanner artifacts, labels). Conservative approach — removes only strictly uniform borders.
     */
    private static int[][] autoCropBorder(int[][] gray) {
        int h = gray.length, w = gray[0].length;
        int top = 0, bottom = h - 1, left = 0, right = w - 1;
        int varianceThreshold = 5;

        while (top < bottom && rowVariance(gray, top, 0, w) < varianceThreshold) top++;
        while (bottom > top && rowVariance(gray, bottom, 0, w) < varianceThreshold) bottom--;
        while (left < right && colVariance(gray, left, top, bottom) < varianceThreshold) left++;
        while (right > left && colVariance(gray, right, top, bottom) < varianceThreshold) right--;

        int newH = bottom - top + 1;
        int newW = right - left + 1;
        if (newH < h * 0.5 || newW < w * 0.5) return gray; // Safety check: discard if over-cropped

        int[][] cropped = new int[newH][newW];
        for (int y = 0; y < newH; y++) {
            System.arraycopy(gray[top + y], left, cropped[y], 0, newW);
        }
        return cropped;
    }

    private static double rowVariance(int[][] gray, int row, int x0, int x1) {
        double sum = 0, sumSq = 0;
        int n = x1 - x0;
        for (int x = x0; x < x1; x++) {
            sum += gray[row][x];
            sumSq += (double) gray[row][x] * gray[row][x];
        }
        double mean = sum / n;
        return (sumSq / n) - (mean * mean);
    }

    private static double colVariance(int[][] gray, int col, int y0, int y1) {
        double sum = 0, sumSq = 0;
        int n = y1 - y0;
        for (int y = y0; y < y1; y++) {
            sum += gray[y][col];
            sumSq += (double) gray[y][col] * gray[y][col];
        }
        double mean = sum / n;
        return (sumSq / n) - (mean * mean);
    }

    /** Global histogram equalization — Normalizes contrast/exposure across different X-ray machines */
    private static int[][] equalizeHistogram(int[][] gray) {
        int h = gray.length, w = gray[0].length;
        int[] hist = new int[256];
        for (int[] row : gray) for (int v : row) hist[v]++;

        int total = h * w;
        int[] cdf = new int[256];
        int cum = 0;
        for (int i = 0; i < 256; i++) {
            cum += hist[i];
            cdf[i] = cum;
        }
        // Find non-zero min CDF value
        int cdfMin = 0;
        for (int i = 0; i < 256; i++) {
            if (cdf[i] != 0) { cdfMin = cdf[i]; break; }
        }
        int denom = total - cdfMin;
        if (denom <= 0) return gray;

        int[] lut = new int[256];
        for (int i = 0; i < 256; i++) {
            lut[i] = (int) Math.round(((cdf[i] - cdfMin) / (double) denom) * 255);
            lut[i] = Math.max(0, Math.min(255, lut[i]));
        }

        int[][] out = new int[h][w];
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
                out[y][x] = lut[gray[y][x]];
        return out;
    }
}