package coursework;

import model.Fitness;
import model.LunarParameters.DataSet;
import model.NeuralNetwork;

/**
 * Example of how to to run the {@link ExampleEvolutionaryAlgorithm} without the need for the GUI
 * This allows you to conduct multiple runs programmatically 
 * The code runs faster when not required to update a user interface
 *
 */
public class StartNoGui {

	public static void main(String[] args) {
		double[] trainFitness = new double[10];
		double[] testFitness = new double[10];

		for (int run = 0; run < 10; run++) {
			Parameters.random = new java.util.Random(System.currentTimeMillis());

			// Train
			Parameters.setDataSet(DataSet.Training);
			NeuralNetwork nn = new ExampleEvolutionaryAlgorithm();
			nn.run();
			trainFitness[run] = nn.best.fitness;

			// Test
			Parameters.setDataSet(DataSet.Test);
			testFitness[run] = Fitness.evaluate(nn);

			System.out.println("Run " + (run + 1)
					+ " | Train: " + String.format("%.4f", trainFitness[run])
					+ " | Test: "  + String.format("%.4f", testFitness[run]));
		}

		// Print means
		double trainMean = java.util.Arrays.stream(trainFitness).average().orElse(0);
		double testMean  = java.util.Arrays.stream(testFitness).average().orElse(0);
		System.out.println("========================");
		System.out.println("Mean Train Fitness: " + String.format("%.4f", trainMean));
		System.out.println("Mean Test Fitness:  " + String.format("%.4f", testMean));
	}
}
