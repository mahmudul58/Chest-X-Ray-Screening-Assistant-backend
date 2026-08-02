package com.example;

import weka.classifiers.Classifier;
import weka.core.Attribute;
import weka.core.DenseInstance;
import weka.core.Instances;
import weka.core.SerializationHelper;
import weka.core.Utils;

import java.awt.image.BufferedImage;
import java.io.File;
import java.util.ArrayList;
import java.util.List;
import javax.imageio.ImageIO;

public class PredictHistogramXray {
    public static void main(String[] args) {
        try {
            String testImagePath = "/Users/mahmudul/Desktop/PNEUMONIA(3419).jpg";
            String modelPath = "/Users/mahmudul/Downloads/Data_added/models/xray_feature_model.model";

            File testFile = new File(testImagePath);
            BufferedImage img = ImageIO.read(testFile);
            if (img == null) {
                System.out.println("Failed to load image.");
                return;
            }

            // 1. Dataset structure - EXACT match with training (previous bug fix:
            //    previously only a 256-bin single histogram was created, but the model was trained
            //    on a 1024-feature 4-grid histogram -> attribute mismatch -> wrong prediction.
            //    Now ImageFeatureExtractor is used consistently across all parts, eliminating any mismatch.)
            List<String> attrNames = ImageFeatureExtractor.getAttributeNames();
            ArrayList<Attribute> attributes = new ArrayList<>();
            for (String name : attrNames) {
                attributes.add(new Attribute(name));
            }

            ArrayList<String> classValues = new ArrayList<>();
            classValues.add("COVID19");
            classValues.add("NORMAL");
            classValues.add("PNEUMONIA");
            attributes.add(new Attribute("class", classValues));

            Instances dataset = new Instances("Predict", attributes, 0);
            dataset.setClassIndex(dataset.numAttributes() - 1);

            // 2. Feature extraction (same as training phase)
            double[] features = ImageFeatureExtractor.extractFeatures(img);

            double[] testValues = new double[dataset.numAttributes()];
            System.arraycopy(features, 0, testValues, 0, features.length);
            testValues[dataset.numAttributes() - 1] = Utils.missingValue();

            DenseInstance newInstance = new DenseInstance(1.0, testValues);
            newInstance.setDataset(dataset);

            // 3. Classifier loading and prediction
            Classifier savedClassifier = (Classifier) SerializationHelper.read(modelPath);

            double predIndex = savedClassifier.classifyInstance(newInstance);
            double[] distributions = savedClassifier.distributionForInstance(newInstance);

            String resultLabel = dataset.classAttribute().value((int) predIndex);
            double confidence = distributions[(int) predIndex] * 100;

            System.out.println("==========================================");
            System.out.println("File Name: " + testFile.getName());
            System.out.println("Prediction Result: " + resultLabel);
            System.out.println(String.format("Probability Confidence: %.2f%%", confidence));
            System.out.println("Full distribution:");
            for (int i = 0; i < distributions.length; i++) {
                System.out.println("  " + dataset.classAttribute().value(i) + ": " + String.format("%.2f%%", distributions[i] * 100));
            }
            System.out.println("==========================================");

        } catch (Exception e) {
            e.printStackTrace();
        }
    }
}