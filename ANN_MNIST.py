import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score
import tensorflow as tf
tf.get_logger().setLevel("ERROR")
tf.compat.v1.logging.set_verbosity(tf.compat.v1.logging.ERROR)
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import GridSearchCV


class MySGD(tf.keras.optimizers.Optimizer):
    def __init__(self, learning_rate=0.01, k_LTP=1.0, k_LTD=1.0, name="MySGD", **kwargs):
        super().__init__(learning_rate=learning_rate, name=name, **kwargs)
        self.k_LTP = k_LTP
        self.k_LTD = k_LTD
        self._is_first = True

    def build(self, variables):
        if self.built:
            return
        super().build(variables)
        self.pv = []
        self.pg = []
        for variable in variables:
            self.pv.append(self.add_variable_from_reference(variable, name="pv"))
            self.pg.append(self.add_variable_from_reference(variable, name="pg"))

    def update_step(self, gradient, variable, learning_rate):
        gradient = tf.cast(gradient, variable.dtype)
        learning_rate = tf.cast(learning_rate, variable.dtype)
        index = self._get_variable_index(variable)
        pv_var = self.pv[index]
        pg_var = self.pg[index]

        new_var_LTD = variable - gradient * learning_rate * self.k_LTD
        new_var_LTP = variable - gradient * learning_rate * self.k_LTP

        if self._is_first:
            self._is_first = False
            new_var = new_var_LTD
        else:
            cond = pg_var > 0
            new_var = tf.where(cond, new_var_LTD, new_var_LTP)

        self.assign(pv_var, variable)
        self.assign(pg_var, gradient)
        self.assign(variable, new_var)

    def get_config(self):
        config = super().get_config()
        config.update({
            "learning_rate": self._serialize_hyperparameter("learning_rate"),
            "k_LTP": self.k_LTP,
            "k_LTD": self.k_LTD,
        })
        return config


def model_init(LTP, LTD):
      #model initialization
    sgd = MySGD(learning_rate=0.002, k_LTP=LTP, k_LTD=LTD)
    model = Sequential([
        Input(shape=(x_train.shape[1],)),
        Dense(200, kernel_initializer='uniform', activation='relu'),
        Dense(10, kernel_initializer='uniform', activation='softmax')
    ])

    # compile the model for model
    model.compile(optimizer=sgd, loss='categorical_crossentropy', metrics=['accuracy'])
    return model


(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# print(x_train.shape, y_train.shape, x_test.shape, y_test.shape)
#Reshaping the data 2D

x_train = x_train.reshape(60000, 784)
x_test = x_test.reshape(10000, 784)
#one- hot encoding the target variable
y_train = to_categorical(y_train)
y_test = to_categorical(y_test)
#Scaling the value
minmax = MinMaxScaler()
x_train = minmax.fit_transform(x_train)
x_test = minmax.transform(x_test)
#Split the tarin data further into trainig set and validationd set

x_train, x_val, y_train, y_val = train_test_split(x_train, y_train, test_size=0.8, random_state=1)
#print(x_train.shape, x_val.shape, y_train.shape, y_val.shape)


# PA 30 min on 08/26
ltp_ltd1 = (0.009954836, 0.009962792)

# PA 30 min on 09/01
#ltp_ltd2 = (0.009999458, 0.009999589)

# PA 30 min on 09/02
#ltp_ltd3 = (0.009929451, 0.009899262)
#ltp_ltd4 = (0.009947503, 0.009968328)
#ltp_ltd5 = (0.00997059, 0.009939245)

#PA 60 min on 08/26 only 1 iteration
#ltp_ltd6 = (0.009660524, 0.009917663)

#PA 60 min on 08/26 4 iterations
#ltp_ltd7 = (0.009731187, 0.009671347)
#ltp_ltd8 = (0.009749631, 0.009709643)
#ltp_ltd9 = (0.009725434, 0.009698208)
#ltp_ltd10 = (0.00971287, 0.009718214)

ltp_ltd_arraies = [ltp_ltd1]
EPOCHS = 5

val_accs = []
models = []     #  Added line to store the trained models

for ltp_ltd in ltp_ltd_arraies:
    LTP = ltp_ltd[0]
    LTD = ltp_ltd[1]
    model_N = model_init(LTP, LTD)
    model_N_fit = model_N.fit(x_train, y_train, epochs=EPOCHS, batch_size=5, validation_data=(x_val, y_val), verbose=0)
    val_acc = model_N_fit.history['val_accuracy']
    # train_acc = model_N_fit.history['train_accuracy']
    print("LTP = {}, LTD = {}, Validation Accuracy: {}".format(LTP, LTD, val_acc))

    # file.write(f"LTP = {LTP}, LTD = {LTD}, Validation Accuracy: {val_acc[-1]}\n")
    val_accs.append(val_acc)
    models.append(model_N)

# Loop over each accuracy array and plot it
for i, accuracy in enumerate(val_accs):
    ltp, ltd = ltp_ltd_arraies[i]   # Get the corresponding LTP and LTD values
    label = f"LTP={ltp:.2e}, LTD={ltd:.2e}" # Format for the legend label
    plt.plot(accuracy, label=label)

# Adding labels and title
plt.title("Validation Accuracy for Different LTP and LTD Values")
plt.xlabel("Epoch")
plt.ylabel("Validation Accuracy")
plt.legend()
plt.grid(True)
plt.tight_layout()
# plt.show()  # Commented out to show image recognition first

#---- Image Recognition Display ----
num_samples = 5 # Number of images to display based on the accuracy
random_indices = np.random.choice(x_test.shape[0], num_samples, replace=False)

plt.figure(figsize=(15, 5))
for i, index in enumerate(random_indices):
    image = x_test[index].reshape(28, 28)   # Reshape back to original image size in pixels
    true_label = np.argmax(y_test[index])

    plt.subplot(1, num_samples, i + 1)
    plt.imshow(image, cmap='gray')
    plt.title(f"True: {true_label}")
    plt.axis('off')

# Make predictions with each model and display the results in image format
    for j, model in enumerate(models):
        prediction = model.predict(x_test[index].reshape(1, -1), verbose=0)     # Reshape for prediction to model
        predicted_label = np.argmax(prediction)
        predicted_label = np.argmax(prediction)
        ltp, ltd = ltp_ltd_arraies[j]
        print(f"Model (LTP={ltp:.2e}, LTD={ltd:.2e}) Prediction: {predicted_label}")  # Print prediction

plt.tight_layout()
plt.show()  # Show the images with predictions from training
