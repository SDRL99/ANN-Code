# Memristor-Aware ANN on MNIST: Simulating RRAM Synaptic Updates with Custom LTP/LTD Gains

A software simulation that trains a small fully connected neural network on MNIST while forcing every weight update to obey the **asymmetric potentiation / depression behavior of an RRAM (memristive) synapse**. The device behavior enters through two numbers, `k_LTP` and `k_LTD`, which come from measured or fitted long-term potentiation (LTP) and long-term depression (LTD) conductance curves. By swapping in the pair measured for a given device condition, you can estimate what classification accuracy a neuromorphic crossbar built from that device could reach, before building the array.

> **Script:** `1_ANN_Yifu_MEMRISTOR code.py` (rename to something without a space, e.g. `ann_memristor_mnist.py`, if you like)

---

## Table of contents

1. [Why this exists](#1-why-this-exists)
2. [Background: RRAM as a synapse in neuromorphic hardware](#2-background-rram-as-a-synapse-in-neuromorphic-hardware)
3. [Pipeline overview](#3-pipeline-overview)
4. [The algorithm: backpropagation + device-aware SGD](#4-the-algorithm-backpropagation--device-aware-sgd)
5. [`MySGD` line by line](#5-mysgd-line-by-line)
6. [How the LTP/LTD values are used to test the model](#6-how-the-ltpltd-values-are-used-to-test-the-model)
7. [How the code mimics RRAM in a neuromorphic system](#7-how-the-code-mimics-rram-in-a-neuromorphic-system)
8. [Data and preprocessing](#8-data-and-preprocessing)
9. [Outputs](#9-outputs)
10. [Installation and usage](#10-installation-and-usage)
11. [Parameter reference](#11-parameter-reference)
12. [Implementation notes, limitations, and extensions](#12-implementation-notes-limitations-and-extensions)

---

## 1. Why this exists

Standard neural-network training assumes that a weight can be changed by exactly the amount the optimizer asks for, equally in both directions. A real RRAM synapse does not behave this way:

- The conductance change per programming pulse is **not the same** for potentiation (conductance up) and depression (conductance down).
- The change is generally **nonlinear** and depends on the current conductance state.
- The device has a limited number of distinguishable states.

If you train a network with ideal SGD and then map the weights onto such devices, accuracy can drop. The reverse approach, used here, is to **put the device's update behavior inside the optimizer**, train under those constraints, and read off the accuracy. This gives a fast, hardware-aware estimate of how suitable a given device (or a given fabrication condition, such as a different post-annealing time) is for neuromorphic computing.

---

## 2. Background: RRAM as a synapse in neuromorphic hardware

In a neuromorphic crossbar:

```
          column 1   column 2   ...   column M
             │          │               │
 row 1  ─────●──────────●───────────────●─────  V₁
             │          │               │
 row 2  ─────●──────────●───────────────●─────  V₂
             │          │               │
  ...        │          │               │
 row N  ─────●──────────●───────────────●─────  Vₙ
             │          │               │
            I₁         I₂              I_M
```

- Each **●** is an RRAM cell whose conductance `G_ij` stores one synaptic weight `w_ij`.
- Input values are applied as voltages `V_i` on the rows.
- By Ohm's law each cell passes `G_ij · V_i`, and by Kirchhoff's current law the column current is `I_j = Σ_i G_ij · V_i`.
- A single read therefore performs a full **vector-matrix multiplication** in one step, which is the dominant operation of a neural network.

**Learning** means changing conductances with voltage pulses:

| Neuroscience term | Device action | Conductance | Neural-network meaning |
|---|---|---|---|
| **LTP** (long-term potentiation) | SET-direction pulses | increases | weight goes **up** |
| **LTD** (long-term depression) | RESET-direction pulses | decreases | weight goes **down** |

Because the real LTP and LTD step sizes differ, they are captured here by two gain factors, `k_LTP` and `k_LTD`.

---

## 3. Pipeline overview

```mermaid
flowchart TD
    A[Load MNIST 60k train / 10k test] --> B[Flatten 28x28 to 784, one-hot labels]
    B --> C[MinMax scale to 0..1]
    C --> D[Split train set: 20% train = 12,000 / 80% validation = 48,000]
    D --> E[For each LTP, LTD pair in ltp_ltd_arraies]
    E --> F[Build 784-200-10 network with MySGD k_LTP, k_LTD]
    F --> G[Train 5 epochs, batch size 5, track val accuracy]
    G --> H[Store history and trained model]
    H --> E
    H --> I[Plot validation accuracy vs epoch for every pair]
    H --> J[Predict 5 random test digits with every model]
```

---

## 4. The algorithm: backpropagation + device-aware SGD

### 4.1 Network

A **multilayer perceptron (MLP)**, the simplest feed-forward artificial neural network:

| Layer | Size | Activation | Parameters |
|---|---|---|---|
| Input | 784 (flattened 28×28 pixels) | n/a | 0 |
| Hidden (`Dense`) | 200 | ReLU | 784·200 + 200 = 156,800 + 200 |
| Output (`Dense`) | 10 (digits 0–9) | Softmax | 200·10 + 10 = 2,000 + 10 |

Total: **159,010 trainable parameters**. Weights are initialized with Keras `'uniform'` (a small symmetric random range around zero).

A fully connected layer maps directly onto a crossbar, which is why an MLP is the standard first benchmark for RRAM synapse arrays.

### 4.2 Loss and training

- **Loss:** categorical cross-entropy on one-hot labels, $L = -\sum_k y_k \log \hat y_k$.
- **Gradients:** standard **backpropagation** computed by TensorFlow.
- **Optimizer:** a custom **mini-batch stochastic gradient descent** (`MySGD`, batch size 5, base learning rate 0.02) that modifies *how the gradient is applied*.

### 4.3 Why a custom optimizer?

Ideal SGD updates each weight as

$$w \leftarrow w - \eta\, g$$

where $g = \partial L/\partial w$. Here the step is scaled by a **direction-dependent device gain**:

$$w \leftarrow w - \eta\, k\, g, \qquad k = \begin{cases} k_{\text{LTD}} & \text{if the previous gradient of this weight was } > 0 \\ k_{\text{LTP}} & \text{otherwise} \end{cases}$$

Backpropagation is unchanged. Only the **weight-update rule** is replaced, and that is exactly the step that happens physically inside the RRAM when a programming pulse is applied. This is a form of **hardware-aware (device-in-the-loop) training**.

With the example values in the script:

| | gain `k` | effective learning rate $\eta k$ (η = 0.02) |
|---|---|---|
| LTP | 0.009954836 | ≈ 1.991 × 10⁻⁴ |
| LTD | 0.009962792 | ≈ 1.993 × 10⁻⁴ |
| ratio LTP/LTD | 0.9992 | n/a |

---

## 5. `MySGD` line by line

`MySGD` subclasses `tf.keras.optimizers.Optimizer` (Keras 3 optimizer API).

### `__init__(learning_rate, k_LTP, k_LTD)`
Stores the two device gains and a flag `_is_first`.

### `build(variables)`
Runs once, when the optimizer first sees the model's variables. For **every** trainable tensor (each kernel and bias) it creates two same-shaped, zero-initialized state tensors via `add_variable_from_reference`:

- `pv`: the weight's previous value (saved each step).
- `pg`: the weight's **previous gradient**, the key to the LTP/LTD decision.

### `update_step(gradient, variable, learning_rate)`
Called once per tensor on every training step:

1. Cast gradient and learning rate to the variable's dtype.
2. Look up this tensor's `pv` / `pg` state.
3. Compute **both candidate updates for every element**:
   - `new_var_LTD = variable - gradient * lr * k_LTD`
   - `new_var_LTP = variable - gradient * lr * k_LTP`
4. Select element-wise with `tf.where(pg_var > 0, new_var_LTD, new_var_LTP)`.
   - `pg > 0` → the weight was last **pushed down** (depression) → use `k_LTD`.
   - `pg ≤ 0` → the weight was last **pushed up** (or never moved) → use `k_LTP`.
5. Save state (`pv ← old weight`, `pg ← current gradient`) and write the new weight.

The selection is **per weight**, so within one step some weights use the LTP gain while others use the LTD gain, just as individual cells in a real array receive different pulse polarities simultaneously.

### `get_config()`
Serializes `learning_rate`, `k_LTP`, `k_LTD` so the optimizer can be saved and reloaded with the model.

---

## 6. How the LTP/LTD values are used to test the model

The script is built to **sweep device conditions**. Each experimentally derived `(LTP, LTD)` pair is one "virtual device."

```python
# PA 30 min on 08/26
ltp_ltd1 = (0.009954836, 0.009962792)

# ... other measurement batches are kept as commented-out candidates ...

ltp_ltd_arraies = [ltp_ltd1]     # <- the list of device conditions to test
EPOCHS = 5
```

In the comments, each tuple is labeled by **treatment and measurement date** (e.g. `PA 30 min on 08/26`, `PA 60 min on 08/26 4 iterations`). Here **PA** is read as *post-annealing* time. The values are dimensionless gain factors, presumably normalized conductance change per update extracted from the fitted LTP/LTD curves of that device.

**For each pair in `ltp_ltd_arraies`, the script:**

1. Builds a **fresh** `784-200-10` network, so every device starts from the same architecture.
2. Passes the pair to `MySGD(learning_rate=0.02, k_LTP=LTP, k_LTD=LTD)` through `model_init(LTP, LTD)`.
3. Trains for `EPOCHS = 5` with `batch_size = 5`, recording **validation accuracy after every epoch**.
4. Prints `LTP = …, LTD = …, Validation Accuracy: [per-epoch list]`.
5. Appends the accuracy history to `val_accs` and the trained network to `models`.

**Comparing devices:** all curves are drawn on one plot (`Validation Accuracy vs Epoch`) with a legend such as `LTP=9.95e-03, LTD=9.96e-03`. The pair that learns fastest and plateaus highest is the better synapse for this task.

**To test more conditions**, uncomment more tuples (or add your own) and extend the list:

```python
ltp_ltd_arraies = [ltp_ltd1, ltp_ltd2, ltp_ltd3, ltp_ltd4, ltp_ltd5]
```

**Qualitative check:** the script then draws 5 random test digits and, for every trained model, runs `model.predict` and prints the predicted label to the console next to the true label.

**Suggested control:** add an ideal reference, `ltp_ltd_ideal = (1.0, 1.0)`. This reduces `MySGD` to ordinary SGD and gives the upper-bound accuracy for the same network.

---

## 7. How the code mimics RRAM in a neuromorphic system

**Important framing:** in this code the RRAM is modeled as the **synapse** (the weight element), not as the neuron. The neurons are the idealized software units (ReLU in the hidden layer, softmax at the output). In hardware, neuron functions are typically implemented in peripheral CMOS circuitry, or by separate threshold-switching/volatile devices.

| Hardware concept | Where it appears in the code |
|---|---|
| Crossbar conductance `G_ij` | Keras `Dense` kernel entries (`w_ij`) |
| Vector-matrix multiply by Ohm + Kirchhoff | `Dense` matrix multiplication in the forward pass |
| Programming pulse that changes conductance | The `update_step` call that rewrites `variable` |
| Potentiation (SET-direction) step size | `k_LTP` |
| Depression (RESET-direction) step size | `k_LTD` |
| Asymmetry between potentiation and depression | `k_LTP ≠ k_LTD` |
| History dependence / hysteresis of the device | The `pg` state: the gain depends on the weight's last update direction |
| Different device batches or treatments | Different `(LTP, LTD)` tuples in `ltp_ltd_arraies` |
| Network-level figure of merit | Validation accuracy per epoch |

**Reading the weight update physically.** A negative gradient means the weight should rise, so a potentiation pulse is applied. A positive gradient means the weight should fall, so a depression pulse is applied. The device does not move by the ideal amount. It moves by an amount scaled by its own `k`. If `k_LTP` and `k_LTD` are mismatched, the weights drift unevenly and accuracy suffers; if they are well matched and appropriately sized, the network trains almost as well as with ideal weights. That trade-off is what the accuracy curves expose.

---

## 8. Data and preprocessing

| Step | Detail |
|---|---|
| Dataset | MNIST, loaded via `tf.keras.datasets.mnist.load_data()` (downloaded automatically) |
| Reshape | 28×28 images → 784-element vectors |
| Labels | One-hot encoded with `to_categorical` (10 classes) |
| Scaling | `MinMaxScaler` fit on the training set and applied to the test set (pixel values → [0, 1]); the scaler is fit before the split, so it never sees test data |
| Split | `train_test_split(test_size=0.8, random_state=1)` on the 60,000 training images → **12,000 for training, 48,000 for validation** |
| Test set | 10,000 images; used only for the visual spot-check at the end |

The small training set (12,000) with batch size 5 gives 2,400 weight updates per epoch, i.e. 12,000 programming events per weight over 5 epochs, which keeps simulations short.

---

## 9. Outputs

1. **Console:** per-pair validation accuracy for each epoch.
2. **Plot:** validation accuracy vs epoch for every `(LTP, LTD)` pair.
3. **Image grid:** 5 random test digits titled with the true label.
4. **Console:** the predicted label of every trained model for each of those digits.

---

## 10. Installation and usage

The optimizer uses the Keras 3 optimizer API (`add_variable_from_reference`, `update_step`), so use a recent TensorFlow (2.16 or newer) or standalone Keras 3.

```bash
pip install "tensorflow>=2.16" numpy matplotlib scikit-learn
# the script also imports pandas and seaborn (currently unused):
pip install pandas seaborn

python ann_memristor_mnist.py
```

---

## 11. Parameter reference

| Parameter | Location | Value | Meaning |
|---|---|---|---|
| `learning_rate` | `model_init` | 0.02 | Base SGD step size η |
| `k_LTP` / `LTP` | `ltp_ltd_arraies` | e.g. 0.009954836 | Update gain when the weight's last move was upward |
| `k_LTD` / `LTD` | `ltp_ltd_arraies` | e.g. 0.009962792 | Update gain when the weight's last move was downward |
| `EPOCHS` | script | 5 | Passes over the training set |
| `batch_size` | `fit` | 5 | Samples per update (small batch = many update events) |
| Hidden units | `model_init` | 200 | Hidden-layer width |
| `test_size` | `train_test_split` | 0.8 | Fraction of the 60k set used for validation |
| `random_state` | `train_test_split` | 1 | Makes the split reproducible |

---

## 12. Implementation notes, limitations, and extensions

### Things worth double-checking in the current code

1. **Gain is chosen from the *previous* gradient, not the current one.** `cond = pg_var > 0` uses the gradient from the last step. If the intent is "pick LTP/LTD by the direction of *this* update," use the current `gradient > 0` instead. The current version models history dependence (the last pulse polarity), which is a legitimate choice but should be stated deliberately.
2. **`_is_first` is a Python flag inside graph-compiled code.** Keras traces `update_step` into a TensorFlow graph, so Python-side state is evaluated when the graph is built, not on every step. As a result, the first tensor traced is likely locked to the LTD branch for the entire run, while the other tensors use the conditional. Because `pg` is initialized to zeros, the conditional already falls to the LTP branch on step one, so the flag is unnecessary. Removing it makes all tensors behave identically.
3. **`pv` is stored but never read.** It can be removed, or used if you later add state-dependent (conductance-dependent) updates.
4. **Absolute scale vs. asymmetry.** With `k ≈ 0.01`, the effective learning rate is ~2 × 10⁻⁴, about 100× smaller than ideal SGD at η = 0.02. When comparing device batches, differences in accuracy may come from this effective step size and not from LTP/LTD asymmetry. To isolate asymmetry, compare at matched mean gain (e.g. normalize so `(k_LTP + k_LTD)/2` is fixed) or sweep η separately.
5. **Minor script issues.** Predicted labels are printed but not shown in the image titles; `predicted_label` is computed twice; `sys`, `pandas`, `seaborn`, `confusion_matrix`, `accuracy_score`, and `GridSearchCV` are imported but unused; there is no TensorFlow/NumPy seed, so results vary slightly run to run (only the data split is seeded).
6. **Final test accuracy is not computed.** Only validation accuracy is reported; `model.evaluate(x_test, y_test)` would add a proper held-out number.

### What the model does *not* capture (natural extensions)

- **State-dependent nonlinearity:** real ΔG depends on the present conductance (large steps near the low-conductance state, saturating near the high one). Here the gain is a constant per direction.
- **Conductance bounds and finite levels:** no clipping to `[G_min, G_max]`, no quantization to a fixed number of states.
- **Variability:** no cycle-to-cycle or device-to-device noise on the update (e.g. multiply the step by a random factor).
- **Read noise, IR drop, and sneak paths** in the crossbar.
- **Signed weights:** real arrays usually use a differential pair of devices (`w = G⁺ − G⁻`) or a reference column to represent negative weights.
- **Biases:** biases are updated with the same device rule here, though in hardware they are often handled outside the array.
- **Neurons:** activations are ideal software functions, with no modeling of hardware neuron circuits.

---

## Acknowledgements and citation

*TODO: add authors, advisor, funding, and the paper(s) this work supports.*
