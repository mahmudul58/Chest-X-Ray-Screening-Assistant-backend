package com.example;

import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpHandler;
import com.sun.net.httpserver.HttpServer;
import weka.classifiers.Classifier;
import weka.core.Attribute;
import weka.core.DenseInstance;
import weka.core.Instances;
import weka.core.SerializationHelper;
import weka.core.Utils;

import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;

public class SimpleServer {

    private static final String MODEL_PATH = "xray_feature_model.model";

    private static Classifier classifier;
    private static Instances datasetTemplate;
    private static List<String> classValues;

    public static void main(String[] args) throws Exception {
        System.out.println("Loading model...");
        classifier = (Classifier) SerializationHelper.read(MODEL_PATH);

        List<String> attrNames = ImageFeatureExtractor.getAttributeNames();
        ArrayList<Attribute> attributes = new ArrayList<>();
        for (String name : attrNames) {
            attributes.add(new Attribute(name));
        }
        classValues = new ArrayList<>();
        classValues.add("COVID19");
        classValues.add("NORMAL");
        classValues.add("PNEUMONIA");
        ArrayList<String> classValuesList = new ArrayList<>(classValues);
        attributes.add(new Attribute("class", classValuesList));

        datasetTemplate = new Instances("Predict", attributes, 0);
        datasetTemplate.setClassIndex(datasetTemplate.numAttributes() - 1);
        System.out.println("Model loading completed.");

        HttpServer server = HttpServer.create(new InetSocketAddress(8080), 0);
        server.createContext("/api/predict", new PredictHandler());
        server.setExecutor(java.util.concurrent.Executors.newFixedThreadPool(4));
        System.out.println("🚀 Simple Java Backend Server running on http://localhost:8080/api/predict");
        server.start();
    }

    static class PredictHandler implements HttpHandler {
        @Override
        public void handle(HttpExchange exchange) {
            try {
                exchange.getResponseHeaders().add("Access-Control-Allow-Origin", "*");
                exchange.getResponseHeaders().add("Access-Control-Allow-Methods", "POST, OPTIONS");
                exchange.getResponseHeaders().add("Access-Control-Allow-Headers", "Content-Type");

                if ("OPTIONS".equalsIgnoreCase(exchange.getRequestMethod())) {
                    exchange.sendResponseHeaders(204, -1);
                    return;
                }

                if ("POST".equalsIgnoreCase(exchange.getRequestMethod())) {
                    InputStream inputStream = exchange.getRequestBody();

                    // Read image directly without any extra color conversion
                    BufferedImage img = ImageIO.read(inputStream);
                    if (img == null) {
                        sendJsonResponse(exchange, 400, "{\"error\":\"Invalid Image\"}");
                        return;
                    }

                    // Extract features directly from the original image (exactly as in terminal)
                    double[] features = ImageFeatureExtractor.extractFeatures(img);

                    double[] testValues = new double[datasetTemplate.numAttributes()];
                    System.arraycopy(features, 0, testValues, 0, features.length);
                    testValues[datasetTemplate.numAttributes() - 1] = Utils.missingValue();

                    DenseInstance instance = new DenseInstance(1.0, testValues);
                    instance.setDataset(datasetTemplate);

                    double classIndex = classifier.classifyInstance(instance);
                    double[] distributions = classifier.distributionForInstance(instance);

                    String resultLabel = datasetTemplate.classAttribute().value((int) classIndex);
                    double confidence = distributions[(int) classIndex] * 100;
                    String status = resultLabel.equals("NORMAL") ? "success" : "danger";

                    // Extract individual probabilities for all three classes (by Index)
                    double probCovid = distributions[0] * 100;
                    double probNormal = distributions[1] * 100;
                    double probPneumonia = distributions[2] * 100;

                    // Attach probabilities object to the JSON response
                    String jsonResponse = String.format(
                            "{\"prediction\":\"%s\",\"confidence\":\"%.2f%%\",\"status\":\"%s\",\"probabilities\":{\"COVID19\":%.2f,\"NORMAL\":%.2f,\"PNEUMONIA\":%.2f}}",
                            resultLabel, confidence, status, probCovid, probNormal, probPneumonia
                    );

                    sendJsonResponse(exchange, 200, jsonResponse);
                } else {
                    exchange.sendResponseHeaders(405, -1);
                }
            } catch (Exception e) {
                e.printStackTrace();
                try {
                    sendJsonResponse(exchange, 500, "{\"error\":\"Server Error: " + e.getMessage() + "\"}");
                } catch (Exception ignored) {}
            }
        }

        private void sendJsonResponse(HttpExchange exchange, int statusCode, String json) throws Exception {
            byte[] bytes = json.getBytes(StandardCharsets.UTF_8);
            exchange.getResponseHeaders().set("Content-Type", "application/json");
            exchange.sendResponseHeaders(statusCode, bytes.length);
            OutputStream os = exchange.getResponseBody();
            os.write(bytes);
            os.close();
        }
    }
}