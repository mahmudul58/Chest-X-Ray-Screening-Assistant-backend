package com.example;

import weka.attributeSelection.InfoGainAttributeEval;
import weka.attributeSelection.Ranker;
import weka.classifiers.meta.FilteredClassifier;
import weka.classifiers.trees.RandomForest;
import weka.core.Instances;
import weka.core.SerializationHelper;
import weka.core.converters.ConverterUtils.DataSource;
import weka.filters.Filter;
import weka.filters.MultiFilter;
import weka.filters.supervised.attribute.AttributeSelection;
import weka.filters.supervised.instance.Resample;

import java.io.File;

public class TrainHistogramModel {
    public static void main(String[] args) {
        try {
            String arffPath = "/Users/mahmudul/Downloads/Data_added/train_features.arff";
            DataSource source = new DataSource(arffPath);
            Instances trainDataset = source.getDataSet();
            trainDataset.setClassIndex(trainDataset.numAttributes() - 1);

            System.out.println("Starting process with " + trainDataset.numAttributes() + " attributes and " + trainDataset.numInstances() + " instances...");

            // ==========================================================
            // Step 1: Honest performance estimation using 10-Fold CV
            // (Both Resample and AttributeSelection reside inside FilteredClassifier here,
            //  so Weka's crossValidateModel properly re-fits them in each fold separately,
            //  providing a reliable estimate without data leakage.)
            // ==========================================================
            Resample resampleFilter = new Resample();
            resampleFilter.setBiasToUniformClass(1.0);
            resampleFilter.setSampleSizePercent(100);

            InfoGainAttributeEval infoGainEval = new InfoGainAttributeEval();
            Ranker ranker = new Ranker();
            ranker.setNumToSelect(Math.min(140, trainDataset.numAttributes() - 1)); // Top 140 features out of 196
            AttributeSelection attrSelection = new AttributeSelection();
            attrSelection.setEvaluator(infoGainEval);
            attrSelection.setSearch(ranker);

            MultiFilter cvMultiFilter = new MultiFilter();
            cvMultiFilter.setFilters(new Filter[]{resampleFilter, attrSelection});

            RandomForest cvBase = buildRandomForest(trainDataset.numAttributes());
            FilteredClassifier cvClassifier = new FilteredClassifier();
            cvClassifier.setFilter(cvMultiFilter);
            cvClassifier.setClassifier(cvBase);

            weka.classifiers.Evaluation cvEval = new weka.classifiers.Evaluation(trainDataset);
            cvEval.crossValidateModel(cvClassifier, trainDataset, 10, new java.util.Random(1));

            System.out.println("\n==========================================");
            System.out.println("=== 10-Fold Cross Validation Result (estimate) ===");
            System.out.println("==========================================");
            System.out.println(cvEval.toSummaryString(false));
            System.out.println(cvEval.toMatrixString("--- CV Confusion Matrix ---"));
            System.out.println(cvEval.toClassDetailsString("--- Per-Class Precision/Recall/F1 ---"));

            // ==========================================================
            // Step 2: Building the final deployed model
            // Resample is applied directly once to balance the TRAINING SET only,
            // so it is no longer embedded inside the deployed classifier. As a result,
            // the filter chain of the final model contains only AttributeSelection — this behaves
            // identically across batch (EvaluateTestFolder) and single-instance (PredictHistogramXray, SimpleServer)
            // environments without any risk of inconsistency.
            // ==========================================================
            resampleFilter.setInputFormat(trainDataset);
            Instances balancedTrainDataset = Filter.useFilter(trainDataset, resampleFilter);
            System.out.println("\nClass balancing completed. Balanced instances: " + balancedTrainDataset.numInstances());

            AttributeSelection finalAttrSelection = new AttributeSelection();
            finalAttrSelection.setEvaluator(new InfoGainAttributeEval());
            Ranker finalRanker = new Ranker();
            finalRanker.setNumToSelect(Math.min(140, balancedTrainDataset.numAttributes() - 1));
            finalAttrSelection.setSearch(finalRanker);

            RandomForest finalBase = buildRandomForest(balancedTrainDataset.numAttributes());

            FilteredClassifier finalClassifier = new FilteredClassifier();
            finalClassifier.setFilter(finalAttrSelection);
            finalClassifier.setClassifier(finalBase);
            finalClassifier.buildClassifier(balancedTrainDataset);

            File modelsDir = new File("/Users/mahmudul/Downloads/Data_added/models");
            if (!modelsDir.exists()) modelsDir.mkdirs();

            String modelPath = "/Users/mahmudul/Downloads/Data_added/models/xray_feature_model.model";
            SerializationHelper.write(modelPath, finalClassifier);
            System.out.println("Successfully saved final model to: " + modelPath);
            System.out.println("(Note: The CV metrics above represent the most reliable performance estimate; the final model is trained on the entire dataset.)");

        } catch (Exception e) {
            e.printStackTrace();
        }
    }

    private static RandomForest buildRandomForest(int numAttributes) throws Exception {
        RandomForest rf = new RandomForest();
        rf.setNumIterations(500);
        rf.setNumExecutionSlots(0);
        rf.setMaxDepth(0);
        rf.setBagSizePercent(80);
        rf.setNumFeatures((int) Math.sqrt(numAttributes));
        return rf;
    }
}