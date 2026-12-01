# GPT From Scratch

In this project I pretrained two small GPT-style language models from scratch in PyTorch to understand how GPT models work. The first is a GPT-1 model that works on individual characters. The second is a GPT-2 upgrade with a tokenizer. Both are small educational models trained on Shakespeare. They are nowhere near the size of OpenAI's originals. as this was ran on a CPU.

## What's in this repo

- `gpt1_from_scratch.ipynb`: GPT-1
- `gpt2-from-scratch.ipynb`: GPT-2
- `gpt1_mini.pt` and `gpt2_mini.pt`: the saved weights from each model.
- `input.txt`: the training text.

### 1. Assess compute
I checked whether PyTorch could find a GPU. My machine is `TODO: CPU / GPU`, so I chose settings to match. I learned that vocabulary size matters a lot for speed. The character model has about 65 tokens, while the GPT-2 tokenizer has 50,257, which makes the output layer much heavier. My first GPT-2 settings were too big for my machine, so I made the model smaller and added progress and timing prints.

### 2. Choose a dataset
I used Tiny Shakespeare, a roughly 1 MB public-domain text that the notebook downloads with `urllib`. I split it 90% for training and 10% for validation. For a CPU-only run, about 10 MB of text, making my dataset is on the small side. A larger set from Project Gutenberg would be a good next step.

### 3. Choose a model architecture
I built the model in stages: a bigram baseline, then self-attention (a simple causal average, then queries, keys and values), then multi-head attention, a feed-forward layer, and a full Transformer block.

**GPT-1:**
- character-level tokens;
- token and position embeddings;
- pre-LayerNorm blocks with residual connections;
- a ReLU feed-forward network.

Settings: `batch_size=16`, `block_size=64`, `n_embd=64`, 4 heads, 4 layers, `dropout=0.0`, `learning_rate=1e-3`, `max_iters=3000`.

**GPT-2:**
- GPT-2's byte-pair-encoding tokenizer via `tiktoken`;
- GELU instead of ReLU;
- a `GPTConfig` class instead of global variables;
- dropout on the residual paths;
- weight tying between the token embeddings and the output layer;
- small-normal weight initialisation.

Settings: `TODO: batch_size, block_size, n_layer, n_head, n_embd, dropout, learning_rate, max_iters`.

### 4. Pretraining
Both models learn to predict the next token using cross-entropy loss and the AdamW optimiser. I tracked training and validation loss as they trained.

| | GPT-1 style | GPT-2 style |
|---|---|---|
| Parameters | 211777 | 7,232,896 |
| Final train loss | ~1.6 (estimated) | 4.5828 (iteration 999) |
| Final validation loss | Loss: 1.7028 (iteration 2900) | 5.0623 (iteration 999) |

The losses aren't directly comparable, because one is per character and the other is per BPE token.

### 5. Store the pretrained model
I saved each model's weights with `torch.save(model.state_dict(), PATH)`, which produced `gpt1_mini.pt` and `gpt2_mini.pt`. To reuse a model, I rebuild it with the same settings and load the weights with `load_state_dict`.

### 6. Generate text
I generate text by giving the model a starting token and repeatedly sampling the next token from its predicted probabilities. The bigram baseline produced mostly random characters. The Transformer models did better because attention lets them use earlier context.

```text
GPT-1:

BUTULET:
I consabess been sorlandy, say'H, but should mest as
Therefy son, bothousons, when as not hosey you!
I appass, and oble thy comin in the other
Now: my beeaty court meve kistick.

AUWYFORIOLY:
Her mine not glardy,
And forst: I we patifain-our ole eotsit.

Comsser:
Cold here a dons curs, ready hand him as not
Nakied; cack for patury kishonous kind
ale flow un retrom his beins.'
But but we are Rombine.

ESCAPUS:
I base me: goded be awars for the sows fack hold, or
fathings and Misabul with

GPT-2:

!
're proud from him;
I will, or else you now, are the drop
And life to yourself of their subject,
AUTOL go canopy to him, and by his guard he mean of lord.
GREULIUS:
It then, and you; for a blood.

Good tongue.
PAULIOLANUS:
BUCKET:
I have gentle did answer counter flight,
Stand much in's throne to their discovery,
Young lawful revolmORY:
With thy extrem nes.
Do Barneth at child;
ISABES OF YORK:
All:
For view of the honour as a hither speak to sounding and love
I be been by your brow!
 We think the with the now where given joy
shall will be, caleth knot nor I canDo not
whill where comfort
Not i'A oath of your coffinah's,
What may you in very en bearingarts
Have to lamentpur I are precious that good worth up the rear o' him fills ' Ginger unto this time.
That now I fear on the seat the speech evident convey thee,
 Vander, fellow name of that the state of his ear
Go were his man take and poll? To the kind
My lord, o' offenders snow and blamed for me.
Are make love with us sorrow as t shows that will think upon feel thouought,
king here ' SC TarbrGreat royalldom of their singingPR'er asmas
Which quite eyes were a warning and by stride,
Of English off; his royal man danger to my boots of a sun;
 behold so!
Now how this Mar mayor tear, therefore at injixt his charms
The soldiers may wrong.
 these extremes of the honour, why, wasstimation of heaven;
Things danger to the head, now I yield joy, brothers at my
The doubt byOPORK:
it unexplum!
 Queenmasedings which I shall run to when they,
That my; to my blood might we suddenly, and her or his assured
I tell him a fortune but and their laws well working;
IOLANUS:
Commake say it:
I will you,Were of the ORDER cheer Here drum. shed my queen; when say in my articles
Better to do say him.
```

### 7. Evaluation
I used validation loss to check that the models were learning and not just memorising the training text. I then converted it to perplexity, which is `exp(validation loss)`. Perplexity can be read as how many tokens the model is effectively choosing between when it predicts the next one, so lower is better.

| | GPT-1 style | GPT-2 style |
|---|---|---|
| Validation loss | 1.70 | 5.06 |
| Perplexity | about 5.5 | about 158 |
| Unit | per character | per BPE token |

The GPT-1 model is choosing between roughly 5 or 6 characters at each step, out of a vocabulary of 65. The GPT-2 model is choosing between roughly 158 tokens, out of a vocabulary of 50,257.

The two numbers can't be compared directly, because one is per character and the other is per BPE token. The GPT-2 model also only trained for 1,000 iterations and its loss was still falling steeply, so its perplexity would keep improving with more training.

### Comparing the generated text

The GPT-1 output is noticeably shorter than the GPT-2 output. Both models pick up the play format of the training data, including the character-name headings, but neither reproduces it cleanly. GPT-2 strings words into more sentence-like sequences and uses more connecting words, so it reads as a little more fluent. Neither model produces text that makes sense, because they learn the surface patterns of Shakespeare without the meaning.

The overall quality of both is poor. This is mostly down to my limits rather than the design. I trained on a CPU, so I kept the models small and the runs short, and I only had time for a limited amount of hyperparameter tuning. The GPT-2 model in particular was still improving when training stopped, so a longer run, a larger model or a bigger dataset should improve the output.

## What I learned
- Attention lets each token look at earlier tokens, and the causal mask stops it looking ahead.
- Residual connections and LayerNorm make deeper models easier to train.
- Vocabulary size and context length have a big effect on training speed.
- Hardware sets the limits on model size, so it pays to run a small test before a long run.

## Limitations
- **Model size:** The models are far smaller than the originals. My GPT-1 model has about 212 thousand parameters and my GPT-2 model has about 7.2 million. The original GPT-1 had roughly 117 million and the smallest GPT-2 roughly 124 million.
- **Dataset size:** Tiny Shakespeare is only about 1.1 million characters, or about 338 thousand GPT-2 tokens. That is too small for a model to learn grammar and meaning, so the output copies the style and layout of the plays but doesn't make sense.
- **Hardware:** I trained on a CPU only, which limited model size, context length (64 tokens) and training time.
- **Short GPT-2 training:** The GPT-2 style model trained for only 1,000 iterations, and its loss was still falling steeply when it stopped.
- **Limited tuning:** I tried only a few hyperparameter settings, so neither model is tuned.
- **Noisy loss estimates:** The GPT-2 model's reported losses are averaged over only 10 batches, so they are approximate.
- **Limited evaluation:** I judged quality using validation loss, perplexity and reading the output. I haven't done a formal evaluation of text quality.
- **Not comparable:** The GPT-1 model works on characters and the GPT-2 model on BPE tokens, so their losses and perplexities can't be compared directly.
