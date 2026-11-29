# Week 7 – Generative AI Programming Practical

## Experiment Title
Inspect Next-Token Probabilities: Logits and Top-K Candidates from a Small Open-Source Model Using Hugging Face Transformers.

## Objective
To inspect how a language model predicts the next token by calculating logits, probabilities, and Top-K candidate tokens using GPT-2.

## Requirements
- Python 3
- PyTorch
- Hugging Face Transformers
- Internet connection

## Libraries Used
- torch
- csv
- transformers

## Model Used
GPT-2 (openai-community/gpt2)

## Implementation
1. Load the GPT-2 language model.
2. Load the tokenizer.
3. Define four input prompts.
4. Convert prompts into token IDs.
5. Generate model predictions.
6. Extract logits for the next token.
7. Convert logits into probabilities using Softmax.
8. Identify the Top-5 next-token candidates.
9. Display candidate tokens and their probabilities.
10. Save the results into a CSV file.

## How to Run
1. Open the project in VS Code.
2. Install the required libraries using:

   `python -m pip install -r requirements.txt`

3. Run the Python program:

   `python main.py`

## Expected Output
- GPT-2 model loading confirmation.
- Input token IDs.
- Top-5 next-token candidates.
- Probability values for each candidate.
- Generated CSV file.

## Output File
`week7_probability_results.csv`

The CSV file contains:
- Prompt
- Rank
- Candidate Token
- Token ID
- Probability

## Conclusion
The experiment demonstrates how GPT-2 predicts the next token using logits and probability distributions. It also helps understand how Top-K sampling candidates are identified in Generative AI.
