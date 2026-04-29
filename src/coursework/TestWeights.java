package coursework;

import java.io.File;
import model.NeuralNetwork;
import model.LunarLander;

public class TestWeights {
	public static void main(String[] args) {
		File file = new File("1776949887098-15.txt");
		NeuralNetwork nn = NeuralNetwork.loadNeuralNetwork(file.getAbsolutePath());
		
		int safeLandings = 0;
		System.out.println("Testing on Training Set:");
		for (int i = 0; i < 10; i++) {
			LunarLander ll = new LunarLander(nn);
			ll.setTrainingStartParameters(i);
			ll.run();
			System.out.println("Scenario " + i + ": safe = " + ll.landedSafely() + ", fitness = " + ll.fitness);
			if (ll.landedSafely()) safeLandings++;
		}
		
		System.out.println("Testing on Test Set:");
		for (int i = 0; i < 10; i++) {
			LunarLander ll = new LunarLander(nn);
			ll.setTestStartParameters(i);
			ll.run();
			System.out.println("Scenario " + i + ": safe = " + ll.landedSafely() + ", fitness = " + ll.fitness);
			if (ll.landedSafely()) safeLandings++;
		}
		System.out.println("Total safe landings: " + safeLandings);
	}
}
