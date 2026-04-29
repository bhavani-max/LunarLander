package coursework;

import java.io.File;
import java.util.ArrayList;
import model.NeuralNetwork;
import model.LunarLander;
import model.LunarParameters;
import model.LunarParameters.DataSet;

public class TestGuiWeights {
	public static void main(String[] args) throws Exception {
		File file = new File("1776949887098-15.txt");
		String[] lines = model.StringIO.readStringsFromFile(file.getAbsolutePath());
		String[] parts = lines[0].split(",");
		double[] weightsArray = new double[parts.length];
		for (int i = 0; i < parts.length; i++) {
			weightsArray[i] = Double.parseDouble(parts[i]);
		}
		
		int hidden = Integer.parseInt(file.getName().split("-")[1].replaceAll(".txt", ""));
		Parameters.setHidden(hidden);
		
		ArrayList<LunarLander> landers = new ArrayList<>();
		ArrayList<Thread> threads = new ArrayList<>();
		
		System.out.println("Starting 8 landers concurrently as GUI does...");
		
		for (int i = 0; i < 8; i++) {
			NeuralNetwork nn = (NeuralNetwork) Parameters.neuralNetworkClass.newInstance();
			nn.setWeights(weightsArray);
			LunarLander ll = new LunarLander(nn);
			ll.setTrainingStartParameters(i);
			landers.add(ll);
			Thread t = new Thread(ll);
			threads.add(t);
			t.start();
		}
		
		for (Thread t : threads) {
			t.join();
		}
		
		int safe = 0;
		for (int i = 0; i < 8; i++) {
			LunarLander ll = landers.get(i);
			System.out.println("Lander " + i + ": safe = " + ll.landedSafely() + ", fitness = " + ll.fitness);
			if (ll.landedSafely()) safe++;
		}
		System.out.println("Total safe: " + safe);
	}
}
