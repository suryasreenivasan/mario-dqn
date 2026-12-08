package com.mario.rl;

import org.deeplearning4j.nn.conf.*;
import org.deeplearning4j.nn.conf.inputs.InputType;
import org.deeplearning4j.nn.conf.layers.*;
import org.deeplearning4j.nn.multilayer.MultiLayerNetwork;
import org.deeplearning4j.nn.weights.WeightInit;
import org.nd4j.linalg.activations.Activation;
import org.nd4j.linalg.learning.config.Adam;
import org.nd4j.linalg.lossfunctions.LossFunctions;

public class NetworkBuilder {

    public static MultiLayerNetwork build(int numActions) {
        MultiLayerConfiguration conf =
            new NeuralNetConfiguration.Builder()
                .seed(42)
                .updater(new Adam(0.00025))
                .weightInit(WeightInit.XAVIER)
                // clip gradients: keeps big TD errors from blowing up the Q values
                .gradientNormalization(GradientNormalization.ClipElementWiseAbsoluteValue)
                .gradientNormalizationThreshold(1.0)
                .list()
                .layer(new ConvolutionLayer.Builder(8,8)
                    .nIn(4).nOut(32).stride(4,4)
                    .activation(Activation.RELU).build())
                .layer(new ConvolutionLayer.Builder(4,4)
                    .nOut(64).stride(2,2)
                    .activation(Activation.RELU).build())
                .layer(new ConvolutionLayer.Builder(3,3)
                    .nOut(64).stride(1,1)
                    .activation(Activation.RELU).build())
                .layer(new DenseLayer.Builder()
                    .nOut(512)
                    .activation(Activation.RELU).build())
                .layer(new OutputLayer.Builder(
                        LossFunctions.LossFunction.MSE)
                    .nOut(numActions)
                    .activation(Activation.IDENTITY).build())
                .setInputType(InputType.convolutional(84,84,4))
                .build();

        MultiLayerNetwork net = new MultiLayerNetwork(conf);
        net.init();
        return net;
    }
}