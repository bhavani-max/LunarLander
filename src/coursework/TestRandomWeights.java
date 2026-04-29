package coursework;

import java.io.File;
import model.NeuralNetwork;
import model.LunarLander;

public class TestRandomWeights {
	public static void main(String[] args) {
		File file = new File("1776949887098-15.txt");
		NeuralNetwork nn = NeuralNetwork.loadNeuralNetwork(file.getAbsolutePath());
		
		int safeLandings = 0;
		System.out.println("Testing on Random Set:");
		for (int i = 0; i < 100; i++) {
			LunarLander ll = new LunarLander(nn);
			// not setting training or test start parameters means it uses random
			ll.run();
			if (ll.landedSafely()) safeLandings++;
		}
		System.out.println("Total safe landings out of 100 random: " + safeLandings);
	}
}
