# 17165: Machine Learning — FS 2026

| Professor | Teaching Assistants | Institute |
|---|---|---|
| Prof. Dr. Volker Roth<br>volker.roth@unibas.ch | giovanni.abati@unibas.ch<br>manuel.jahn@unibas.ch<br>kumar.shashwat@stud.unibas.ch | Department of Mathematics<br>and Computer Science<br>Spiegelgasse 1, 4051 Basel |

# Exercise Sheet 2

**Due date: Tuesday, March 10th 2026, 14:00**

## About the Exercise Sheets

- We prepare this exercise sheets with the hope that you find them useful for deepening your understanding of the lecture and maybe learn something beyond.
- Submission is *not mandatory*. The exercises are meant for your own learning benefit. They will not have any influence on the grade of the course.
- We will not be able to provide individual feedback to your submissions. However, if you submit, it can give us a general idea of how you are dealing with the exercises and what is easy or difficult for you. Like this, we can adjust the exercise classes to your needs.
- You can submit on ADAM.
- Please submit your own solution only; in particular, do not submit purely AI-generated answers.
- We encourage you to work in teams because it makes the learning experience more pleasant. If you work in teams, please submit only one solution per team.
- As usual, write down your solutions in a way that your reasoning and solution path is understandable. For coding exercises, make sure that your code is executable and that your implementation works. If you encounter problems and cannot solve them, add additional notes and comments to your solution about where you think the error is or what you have tried and tested so far.

## The Number Game

The number game is an excellent way of learning about important concepts from Bayesian machine learning.

We use the setup from the lecture: Someone tells us a couple of numbers $\mathcal{D} = \{d_1, d_2, \dots\}$ between 1 and 100. We will consider the hypothesis space $\mathcal{H} = \{h_1, h_2, \dots\} = \{$"even", "odd", "multiples of 4", "multiples of 8", "multiples of 16", "powers of two", "powers of 2 except for 32", "powers of 2 except for 32 and 64"$\}$. Your task is to build an algorithm that says how likely a certain concept is given the data and a generator of plausible future numbers.

Use the provided code template for the implementation.

## Exercises

1. **(On paper)** We start with the **likelihood** model $p(\mathcal{D}|h)$. Starting with only one data point, it is equal to $p(d_1|h)$. Which likelihood model did we use in the lecture and how does it depend on the hypotheses? How does it generalize once you have observed several numbers $p(\mathcal{D}|h)$ and what is the important underlying assumption regarding how each number is sampled?

   **(Coding)** Implement the likelihood.

2. **(On paper)** We are trying to mimic a human **prior** here. What prior probability $p(h)$ would you assign to each hypothesis? Which properties do your assigned values need to fulfill?

   **(Coding)** Implement the prior probability by hard-coding your chosen values into the code.

3. **(On paper)** What's the meaning of the **posterior** within our task? How can we compute it?

   **(Coding)** Implement the computation of the posterior as well as the maximum-a-posterior ("MAP") estimate. At this point, you can launch the program for the first time and see how probable the different hypotheses are given the data. When you close the current plot, the algorithm is re-run with the next number from the sequence and the next plot opens.

4. **(On paper)** On the other hand, what does the **posterior predictive** mean in the context of our task? How is it computed? Which hypotheses does it pick for its computation? Which assumption is also here important?

   **(Coding)** Implement the computation of the posterior predictive. Launch the code again and watch how the distribution over plausible numbers evolve as more numbers are provided.

---

*Template for this sheet: [`02_number_game.py`](02_number_game.py)*
