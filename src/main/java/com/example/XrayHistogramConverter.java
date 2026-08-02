package com.example;

import java.awt.image.BufferedImage;
import java.io.File;
import java.io.PrintWriter;
import java.util.List;
import javax.imageio.ImageIO;

public class XrayHistogramConverter {
    public static void main(String[] args) {
        String inputFolder = "/Users/mahmudul/Downloads/Data_added/train";
        String outputFile = "/Users/mahmudul/Downloads/Data_added/train_features.arff";
        String[] classes = {"COVID19", "NORMAL", "PNEUMONIA"};

        try (PrintWriter writer = new PrintWriter(new File(outputFile))) {
            writer.println("@relation CovidXrayGridFeatures");

            List<String> attrNames = ImageFeatureExtractor.getAttributeNames();
            for (String name : attrNames) {
                writer.println("@attribute " + name + " numeric");
            }
            writer.println("@attribute class {COVID19,NORMAL,PNEUMONIA}");
            writer.println("@data");

            System.out.println("Processing images -> " + attrNames.size() + " features per image (histogram + GLCM texture + edge density)...");

            int processed = 0;
            for (String className : classes) {
                File folder = new File(inputFolder + "/" + className);
                File[] files = folder.listFiles(f -> f.getName().toLowerCase().endsWith(".jpg") ||
                        f.getName().toLowerCase().endsWith(".jpeg") ||
                        f.getName().toLowerCase().endsWith(".png"));
                if (files == null) continue;

                for (File file : files) {
                    BufferedImage img = ImageIO.read(file);
                    if (img == null) continue;

                    double[] features = ImageFeatureExtractor.extractFeatures(img);

                    StringBuilder row = new StringBuilder();
                    for (double v : features) {
                        row.append(v).append(",");
                    }
                    row.append(className);
                    writer.println(row.toString());

                    processed++;
                    if (processed % 100 == 0) System.out.println("Processed " + processed + " images...");
                }
                System.out.println("Finished processing folder: " + className);
            }
            System.out.println("Successfully generated ARFF (" + processed + " images): " + outputFile);
        } catch (Exception e) {
            e.printStackTrace();
        }
    }
}
