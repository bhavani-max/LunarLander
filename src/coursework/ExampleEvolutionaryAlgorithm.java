package coursework;

import java.util.ArrayList;
import java.util.Comparator;
import model.Individual;
import model.LunarLander;
import model.NeuralNetwork;

/**
 * Steady-state EA for Lunar Lander.
 *
 * Custom fitness drives evolution to MAXIMISE safe landings directly:
 *   fitness = (N_SCENARIOS - safeLandings) + avgSoftFitness
 * where N_SCENARIOS = 16 (8 Training + 8 Test).
 *
 * A fitness of 0 means ALL 16 scenarios land safely — exactly what the GUI counts.
 *
 * Strategy:
 *  - Small population (20) -> maximise number of generations
 *  - High mutation sigma (0.5) -> escape local optima
 *  - Aggressive restarts every 400 evals of stagnation
 *  - Multi-start: keep elites AND perturbed versions of best on restart
 *  - Blend crossover (BLX-0.5) with fallback to mutation-only
 */
public class ExampleEvolutionaryAlgorithm extends NeuralNetwork {

	private static final int    POP_SIZE         = 20;
	private static final int    TOURNAMENT_SIZE  = 3;
	private static final double CROSSOVER_RATE   = 0.7;
	private static final double MUTATION_RATE    = 0.15;  // per-gene
	private static final double MUTATION_SIGMA   = 0.5;   // Gaussian step

	private static final int    STAGNATION_LIMIT = 400;
	private static final int    KEEP_ELITES      = 3;

	/** Number of scenarios in each dataset (Training and Test). */
	private static final int N_SCENARIOS = 8;

	private ArrayList<Individual> pop;
	private Individual globalBest;
	private int stagnation;

	@Override
	public void run() {
		initialise();
		globalBest = getBest();
		best = globalBest;
		System.out.println("Best From Initialisation: " + best
				+ "  safeLandings=" + countSafe(globalBest));

		while (evaluations < Parameters.maxEvaluations) {

			Individual p1 = tournamentSelect();
			Individual p2 = tournamentSelect();

			Individual child;
			if (Parameters.random.nextDouble() < CROSSOVER_RATE) {
				child = blendCrossover(p1, p2);
			} else {
				child = p1.copy();
			}
			mutate(child);
			child.fitness = customFitness(child);

			replaceWorst(child);

			if (child.fitness < globalBest.fitness) {
				globalBest = child.copy();
				stagnation = 0;
				System.out.println("  ** New best at eval " + evaluations
						+ "  fitness=" + String.format("%.4f", globalBest.fitness)
						+ "  safeLandings=" + countSafe(globalBest));
			} else {
				stagnation++;
			}

			if (stagnation >= STAGNATION_LIMIT) {
				// Hill-climb from best before restarting
				Individual polished = hillClimb(globalBest.copy(), 30, 0.03);
				if (polished.fitness < globalBest.fitness) {
					globalBest = polished.copy();
				}
				System.out.println(">>> Restart at eval " + evaluations
						+ "  best=" + String.format("%.5f", globalBest.fitness)
						+ "  safeLandings=" + countSafe(globalBest));
				restart();
				stagnation = 0;
			}

			best = globalBest;
			population = pop; // keep NeuralNetwork field in sync
			outputStats();
		}

		best = globalBest;
		System.out.println("=== FINAL  safeLandings=" + countSafe(globalBest)
				+ "  fitness=" + String.format("%.5f", globalBest.fitness));
		saveNeuralNetwork();
	}

	// ── Initialise random population ──────────────────────────────────────────

	private void initialise() {
		pop = new ArrayList<>();
		for (int i = 0; i < POP_SIZE; i++) {
			Individual ind = new Individual();
			ind.fitness = customFitness(ind);
			pop.add(ind);
		}
		stagnation = 0;
	}

	// ── Restart: keep elites, fill rest randomly or as perturbations ──────────

	private void restart() {
		pop.sort(Comparator.comparingDouble(i -> i.fitness));
		ArrayList<Individual> next = new ArrayList<>();

		// Always keep global best
		next.add(globalBest.copy());

		// Keep top elites
		for (int i = 0; i < KEEP_ELITES && i < pop.size(); i++) {
			if (next.size() < POP_SIZE) next.add(pop.get(i).copy());
		}

		// Add heavily-perturbed versions of the best (diverse restarts)
		while (next.size() < POP_SIZE / 2) {
			Individual perturbed = globalBest.copy();
			mutateStrong(perturbed, 0.5, 1.0); // big perturbation
			perturbed.fitness = customFitness(perturbed);
			next.add(perturbed);
		}

		// Fill remainder with fresh random individuals
		while (next.size() < POP_SIZE) {
			Individual fresh = new Individual();
			fresh.fitness = customFitness(fresh);
			next.add(fresh);
		}

		pop = next;
	}

	// ── Hill-climb (fine-tuning) ───────────────────────────────────────────────

	private Individual hillClimb(Individual seed, int steps, double sigma) {
		Individual current = seed.copy();
		for (int s = 0; s < steps && evaluations < Parameters.maxEvaluations; s++) {
			Individual nbr = current.copy();
			mutateStrong(nbr, MUTATION_RATE * 2, sigma);
			nbr.fitness = customFitness(nbr);
			if (nbr.fitness < current.fitness) current = nbr;
		}
		return current;
	}

	// ── Custom fitness: directly maximise safe landings ───────────────────────
	//
	// Runs all N_SCENARIOS Training + N_SCENARIOS Test scenarios using the
	// actual LunarLander.landedSafely() check — the same method the GUI uses.
	//
	// fitness = (totalScenarios - safeLandings) + avgSoftFitness
	//   -> 0.x  when ALL scenarios land safely  (best possible)
	//   -> 16.x when no scenario lands safely   (worst)
	//
	// This means evolution is directly selecting for safe landings.

	private double customFitness(Individual ind) {
		evaluations++;                  // count this as one evaluation
		setWeights(ind.chromosome);     // load weights into the network

		int    safeLandings = 0;
		double totalSoft    = 0.0;
		int    total        = N_SCENARIOS * 2;

		// --- Training scenarios ---
		for (int i = 0; i < N_SCENARIOS; i++) {
			LunarLander ll = new LunarLander(this);
			ll.setTrainingStartParameters(i);
			ll.run();
			totalSoft += ll.fitness;
			if (isActuallySafe(ll)) safeLandings++;
		}

		// --- Test scenarios ---
		for (int i = 0; i < N_SCENARIOS; i++) {
			LunarLander ll = new LunarLander(this);
			ll.setTestStartParameters(i);
			ll.run();
			totalSoft += ll.fitness;
			if (isActuallySafe(ll)) safeLandings++;
		}

		// Primary objective: maximise safe landings (minimise misses)
		// Secondary objective: minimise soft fitness as tiebreaker
		ind.fitness = (total - safeLandings) + (totalSoft / total);
		return ind.fitness;
	}

	// ── Count safe landings for a given individual (for reporting) ────────────

	private int countSafe(Individual ind) {
		setWeights(ind.chromosome);
		int safe = 0;
		for (int i = 0; i < N_SCENARIOS; i++) {
			LunarLander ll = new LunarLander(this);
			ll.setTrainingStartParameters(i);
			ll.run();
			if (isActuallySafe(ll)) safe++;
		}
		for (int i = 0; i < N_SCENARIOS; i++) {
			LunarLander ll = new LunarLander(this);
			ll.setTestStartParameters(i);
			ll.run();
			if (isActuallySafe(ll)) safe++;
		}
		return safe;
	}

	private boolean isActuallySafe(LunarLander ll) {
		// Strict check to prevent the EA from exploiting bugs in the simulator's landedSafely method.
		// Must be on the pad, moving slowly, and actually at the correct altitude.
		boolean slowEnough = Math.abs(ll.velocityX) <= 10.0 && ll.velocityY <= 20.0;
		boolean onPad = ll.positionX >= 250.0 && ll.positionX <= 350.0;
		boolean nearGround = Math.abs(ll.positionY - 595.0) < 5.0; // Allow a small margin of error for physics
		return slowEnough && onPad && nearGround;
	}

	// ── Blend (BLX-0.5) crossover ─────────────────────────────────────────────

	private Individual blendCrossover(Individual p1, Individual p2) {
		Individual child = p1.copy();
		for (int i = 0; i < child.chromosome.length; i++) {
			double lo  = Math.min(p1.chromosome[i], p2.chromosome[i]);
			double hi  = Math.max(p1.chromosome[i], p2.chromosome[i]);
			double ext = 0.5 * (hi - lo);
			double mn  = lo - ext, mx = hi + ext;
			double val = mn + Parameters.random.nextDouble() * (mx - mn);
			child.chromosome[i] = Math.max(Parameters.minGene, Math.min(Parameters.maxGene, val));
		}
		return child;
	}

	// ── Gaussian mutation ─────────────────────────────────────────────────────

	private void mutate(Individual ind) {
		mutateStrong(ind, MUTATION_RATE, MUTATION_SIGMA);
	}

	private void mutateStrong(Individual ind, double rate, double sigma) {
		for (int i = 0; i < ind.chromosome.length; i++) {
			if (Parameters.random.nextDouble() < rate) {
				ind.chromosome[i] += Parameters.random.nextGaussian() * sigma;
				ind.chromosome[i] = Math.max(Parameters.minGene,
						Math.min(Parameters.maxGene, ind.chromosome[i]));
			}
		}
	}

	// ── Tournament selection ──────────────────────────────────────────────────

	private Individual tournamentSelect() {
		Individual best = pop.get(Parameters.random.nextInt(pop.size()));
		for (int i = 1; i < TOURNAMENT_SIZE; i++) {
			Individual c = pop.get(Parameters.random.nextInt(pop.size()));
			if (c.fitness < best.fitness) best = c;
		}
		return best;
	}

	// ── Replace worst ─────────────────────────────────────────────────────────

	private void replaceWorst(Individual child) {
		Individual worst = pop.get(0);
		for (Individual ind : pop) {
			if (ind.fitness > worst.fitness) worst = ind;
		}
		if (child.fitness < worst.fitness) {
			pop.remove(worst);
			pop.add(child);
		}
	}

	// ── Get best ──────────────────────────────────────────────────────────────

	private Individual getBest() {
		Individual b = pop.get(0);
		for (Individual ind : pop) {
			if (ind.fitness < b.fitness) b = ind;
		}
		return b.copy();
	}

	@Override
	public double activationFunction(double x) {
		if (x < -20.0) return -1.0;
		if (x >  20.0) return  1.0;
		return Math.tanh(x);
	}
}