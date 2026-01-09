import tensorflow as tf
import numpy as np
import pandas as pd
import os
import sys
import re
import itertools
from tensorflow import keras
from tensorflow.keras import layers, regularizers, initializers, Model, Input

tf.reset_default_graph()

# SET ENV
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
config = tf.ConfigProto()
config.intra_op_parallelism_threads = 44
config.inter_op_parallelism_threads = 44
config.gpu_options.allow_growth=True


# load the arguments
profiles_filename = sys.argv[1]
mask_filename = sys.argv[2]
learning_rate_input = float(sys.argv[3])
dropout_rate_input = float(sys.argv[4])
epochs_input = int(sys.argv[5])
pseudo_count = float(sys.argv[6])


# load data, row are features (taxa) and columns are samples at different time points
x_data = pd.read_csv(profiles_filename, index_col = 2).iloc[:, 2:] #Row: each sample, Column: Features
cluster_num = len(x_data["cluster"].unique().tolist())
cluster_df_list = []

# features are ordered based on cluster (e.g. phylum)
# split the data into different blocks (each block corresponds to a cluster of features)
for i in range(cluster_num) :
	tmp_cluster = pd.DataFrame(x_data[x_data["cluster"] == i])
	del tmp_cluster["cluster"]
	tmp_cluster = tmp_cluster.T
	cluster_df_list.append(tmp_cluster)


# mask data indicating whether the metagenomics is observed (1) or missing (0) at a time point for each sample
mask_data = pd.read_csv(mask_filename, index_col = 0) #Row: sample, Column: timepoint
mask_data.columns = mask_data.columns.astype('int')
num_timepoint = len(mask_data.columns)
mask_vector = mask_data.values
mask_vector = mask_vector.reshape(-1, num_timepoint, 1)

# get all the time points
timepoints = mask_data.columns.tolist()
time_list = []
for i in range(len(mask_data)) :
    time_list.extend(timepoints)

# create a one hot encoding for time points
time_df = pd.DataFrame({'month' : time_list})
time_label_input = pd.get_dummies(time_df['month'])
pattern = r'-?\d+(?:\.\d+)?'
timelist = [re.findall(pattern, s) for s in time_label_input.columns]
timelist = [[float(n) for n in sublist] for sublist in timelist]
timelist = list(itertools.chain.from_iterable(timelist))
time_label = time_label_input.values
time_label = time_label.reshape(-1, num_timepoint, num_timepoint)


del x_data["cluster"]
x_data = x_data.T # transpose to Row: timepoint, Column: feature
num_feature = len(x_data.columns)

x = x_data.values
x = x.reshape(-1, num_timepoint, num_feature)
num_samples = len(x)

cluster_feature_num_list = []
for i in range(cluster_num) :
	cluster_feature_num_list.append(len(cluster_df_list[i].columns))
	cluster_df_list[i] = cluster_df_list[i].values
	cluster_df_list[i] = cluster_df_list[i].reshape(-1, num_timepoint, cluster_feature_num_list[i])

# Add timepoint values for each longitiudinal sample as a new column
mask_data_tmp = mask_data.T # Row: timepoint, Column: sample
mask_data_tmp.reset_index(inplace = True, drop = True)
sample_list = mask_data_tmp.columns.tolist()
mask_data_tmp['time'] = timelist

# calculate adjacent time gap, taking into account missing time points
dict_timedecay_f = {}
dict_timedecay_b = {}

for sample in sample_list :
	dict_timedecay_f[sample] = []
	dict_timedecay_b[sample] = []

for sample in sample_list :
	for time in range(num_timepoint) :
		if time == 0 :
			tmp = 0
			dict_timedecay_f[sample].append(0)
		else :
			if mask_data_tmp[sample][time-1] == 1 :
				tmp = mask_data_tmp['time'][time] - mask_data_tmp['time'][time-1]
				dict_timedecay_f[sample].append(tmp)
			else :
				tmp += mask_data_tmp['time'][time] - mask_data_tmp['time'][time-1]
				dict_timedecay_f[sample].append(tmp)


for sample in sample_list :
	for time in range(num_timepoint-1, -1, -1) :
		if time == num_timepoint-1 :
			tmp = 0
			dict_timedecay_b[sample].append(0)
		else :
			if mask_data_tmp[sample][time+1] == 1 :
				tmp = abs(mask_data_tmp['time'][time] - mask_data_tmp['time'][time+1])
				dict_timedecay_b[sample].append(tmp)
			else :
				tmp += abs(mask_data_tmp['time'][time] - mask_data_tmp['time'][time+1])
				dict_timedecay_b[sample].append(tmp)

dict_timedecay_f = pd.DataFrame(dict_timedecay_f)
dict_timedecay_f = dict_timedecay_f.T
timeDecay_forward = dict_timedecay_f.values.reshape(-1, num_timepoint, 1)

dict_timedecay_b = pd.DataFrame(dict_timedecay_b)
dict_timedecay_b = dict_timedecay_b.T
timeDecay_backward = dict_timedecay_b.values.reshape(-1, num_timepoint, 1)


# Helper: Fully connected + BatchNorm
def fc_bn(x, units, training, name):
	x = layers.Dense(
		units,
		kernel_initializer=initializers.VarianceScaling(),
		kernel_regularizer=regularizers.l2(0.01),
		name=f"{name}_dense"
	)(x)
	x = layers.BatchNormalization(name=f"{name}_bn")(x, training=training)
	return x

# Helper: Softmax for numpy arrays
def softmax(x):
	e_x = np.exp(x - np.max(x))
	return e_x / e_x.sum()

# Inputs
tf_X = Input(shape=(num_timepoint, num_feature), name="X")
tf_Y_time = Input(shape=(num_timepoint, num_timepoint), name="Y_time")
tf_mask = Input(shape=(num_timepoint, 1), name="mask")
tf_timeDecay_f = Input(shape=(num_timepoint, 1), name="timeDecay_f")
tf_timeDecay_b = Input(shape=(num_timepoint, 1), name="timeDecay_b")
tf_X_cluster_list = [
	Input(shape=(num_timepoint, cluster_feature_num_list[i]), name=f"X_cluster_{i}")
	for i in range(len(cluster_df_list))
]

# CNN layer for feature extraction
def cnn_layer(x, num_feature, name, dropout_rate):
	x = layers.Conv1D(16, 3, padding='same', activation='leaky_relu', name=f"{name}_conv1")(x)
	x = layers.Dropout(dropout_rate)(x)
	x = layers.MaxPooling1D(pool_size=1, padding='same')(x)
	x = layers.Conv1D(8, 3, padding='same', activation='leaky_relu', name=f"{name}_conv2")(x)
	x = layers.Dropout(dropout_rate)(x)
	x = layers.MaxPooling1D(pool_size=1, padding='same')(x)
	return x

# Generator model
def build_generator(input_x, cluster_x, mask, timedecay_x_f, timedecay_x_b, dropout_rate):
	# CNN feature extraction for each cluster
	cluster_cnn_features = [
		cnn_layer(cluster_x[i], cluster_feature_num_list[i], f"cnn_cluster_{i}", dropout_rate)
		for i in range(len(cluster_x))
	]
	cluster_cnn_feature = layers.Concatenate(axis=-1)(cluster_cnn_features) if len(cluster_cnn_features) > 1 else cluster_cnn_features[0]
	# Bidirectional RNN
	rnn = layers.Bidirectional(
		layers.SimpleRNN(10, return_sequences=True), merge_mode=None, name="bi_rnn"
	)(cluster_cnn_feature)
	rnn_f, rnn_b = rnn
	output_rnn_f = layers.TimeDistributed(layers.Dense(num_feature), name="td_dense_f")(rnn_f)
	output_rnn_b = layers.TimeDistributed(layers.Dense(num_feature), name="td_dense_b")(rnn_b)
	difference_fb = tf.abs(output_rnn_f - output_rnn_b)
	# Time decay
	timedecay_f_fc = layers.LeakyReLU()(fc_bn(timedecay_x_f, 1, True, "timdecay_f_fc"))
	timedecay_f_max = tf.maximum(tf.zeros_like(timedecay_f_fc), timedecay_f_fc)
	lamda_f = tf.exp(-timedecay_f_max)
	timedecay_b_fc = layers.LeakyReLU()(fc_bn(timedecay_x_b, 1, True, "timdecay_b_fc"))
	timedecay_b_max = tf.maximum(tf.zeros_like(timedecay_b_fc), timedecay_b_fc)
	lamda_b = tf.exp(-timedecay_b_max)
	# Imputation
	x_estimated = lamda_f * output_rnn_f + lamda_b * output_rnn_b
	x_real_mask = input_x * mask
	x_estimated_mask = x_estimated * (1 - mask)
	x_imputed = x_real_mask + x_estimated_mask
	return x_estimated, x_imputed, x_real_mask, x_estimated_mask, difference_fb

# Discriminator model
def build_discriminator(X):
	lstm = layers.LSTM(10, return_sequences=True, name="lstm")(X)
	sm_out = layers.Softmax(name="softmax_label")(fc_bn(lstm, num_timepoint, True, "logits_label"))
	output_lstm2 = layers.TimeDistributed(layers.Dense(2), name="td_dense2")(lstm)
	logits = fc_bn(output_lstm2, 1, True, "logits")
	predicted_value = layers.Activation('sigmoid', name="sigmoid")(logits)
	return predicted_value, logits, sm_out

# Build models
x_estimated, x_imputed, x_real_mask, x_estimated_mask, difference_fb = build_generator(
	tf_X, tf_X_cluster_list, tf_mask, tf_timeDecay_f, tf_timeDecay_b, dropout_rate_input
)
D_real_pred, D_real_logits, D_real_logits_label = build_discriminator(x_real_mask)
D_fake_pred, D_fake_logits, D_fake_logits_label = build_discriminator(x_estimated_mask)

# Losses
bce = keras.losses.BinaryCrossentropy(from_logits=True)
d_real_loss = bce(tf.ones_like(D_real_logits), D_real_logits)
d_fake_loss = bce(tf.zeros_like(D_fake_logits), D_fake_logits)
disc_loss = d_real_loss + d_fake_loss
time_class_loss = tf.reduce_mean(-tf.reduce_sum(tf_Y_time * tf.math.log(D_real_logits_label + 1e-10), axis=1))
d_loss = disc_loss + time_class_loss

gen_loss = bce(tf.ones_like(D_fake_logits), D_fake_logits)
masked_reconstruction_loss = tf.reduce_mean(tf.abs(x_real_mask - x_estimated * tf_mask))
consistency_loss = tf.reduce_mean(difference_fb)
g_loss = gen_loss + masked_reconstruction_loss + consistency_loss

# Keras Model for training
class DeepMicroGenTrainer(keras.Model):
	def __init__(self, **kwargs):
		super().__init__(**kwargs)
		# All layers are defined in build_generator/build_discriminator

	def train_step(self, data):
		# Unpack data
		x, y_time, mask, tdf, tdb, *x_clusters = data
		with tf.GradientTape(persistent=True) as tape:
			# Generator forward
			x_est, x_imp, x_real_m, x_est_m, diff_fb = build_generator(
				x, x_clusters, mask, tdf, tdb, dropout_rate_input
			)
			# Discriminator forward
			D_real_pred, D_real_logits, D_real_logits_label = build_discriminator(x_real_m)
			D_fake_pred, D_fake_logits, D_fake_logits_label = build_discriminator(x_est_m)
			# Losses
			d_real_loss = bce(tf.ones_like(D_real_logits), D_real_logits)
			d_fake_loss = bce(tf.zeros_like(D_fake_logits), D_fake_logits)
			disc_loss = d_real_loss + d_fake_loss
			time_class_loss = tf.reduce_mean(-tf.reduce_sum(y_time * tf.math.log(D_real_logits_label + 1e-10), axis=1))
			d_loss = disc_loss + time_class_loss
			gen_loss = bce(tf.ones_like(D_fake_logits), D_fake_logits)
			masked_reconstruction_loss = tf.reduce_mean(tf.abs(x_real_m - x_est * mask))
			consistency_loss = tf.reduce_mean(diff_fb)
			g_loss = gen_loss + masked_reconstruction_loss + consistency_loss
		# Gradients
		d_vars = self.trainable_variables
		g_vars = self.trainable_variables
		d_grads = tape.gradient(d_loss, d_vars)
		g_grads = tape.gradient(g_loss, g_vars)
		self.optimizer.apply_gradients(zip(d_grads, d_vars))
		self.optimizer.apply_gradients(zip(g_grads, g_vars))
		return {"d_loss": d_loss, "g_loss": g_loss}

# Prepare data for training
inputs = [x, time_label, mask_vector, timeDecay_forward, timeDecay_backward] + cluster_df_list

# Model instantiation and training
trainer = DeepMicroGenTrainer()
trainer.compile(optimizer=keras.optimizers.Adam(learning_rate=learning_rate_input))
trainer.fit(inputs, epochs=epochs_input, batch_size=num_samples)

# Imputation and post-processing
imputed_dataset = trainer.predict(inputs)
imputed_dataset_reshape = imputed_dataset.reshape(-1, num_feature)
imputed_dataset_reshape_df = pd.DataFrame(imputed_dataset_reshape)
imputed_dataset_reshape_df.columns = x_data.columns
imputed_dataset_reshape_df.index = x_data.index
imputed_dataset_reshape_df = imputed_dataset_reshape_df.T
imputed_dataset_reshape_df.to_csv("imputed_dataset_from_DeepMicroGen_clr.csv", mode="w", index=True)
imputed_dataset_reshape_df_scaled = softmax(imputed_dataset_reshape_df)
sample_list = imputed_dataset_reshape_df_scaled.columns
for sample in sample_list:
	for j in range(len(imputed_dataset_reshape_df_scaled)):
		if imputed_dataset_reshape_df_scaled[sample][j] < pseudo_count:
			imputed_dataset_reshape_df_scaled[sample][j] = 0
for sample in sample_list:
	tmp_diff = 1 - imputed_dataset_reshape_df_scaled[sample].sum()
	tmp_sample = imputed_dataset_reshape_df_scaled[sample]
	non_zero_count = len(tmp_sample[tmp_sample != 0.0])
	add_pseudo = tmp_diff / non_zero_count
	for j in range(len(tmp_sample)):
		if imputed_dataset_reshape_df_scaled[sample][j] != 0.0:
			imputed_dataset_reshape_df_scaled[sample][j] += add_pseudo
imputed_dataset_reshape_df_scaled.index = imputed_dataset_reshape_df.index
imputed_dataset_reshape_df_scaled.to_csv("imputed_dataset_from_DeepMicroGen_scaled.csv", mode="w", index=True)

# --- Explanation ---
# - All layers use Keras for modularity and simplicity.
# - CNN layers extract local features from each cluster.
# - Bidirectional RNN captures temporal dependencies in both directions.
# - Time decay layers model the effect of time gaps.
# - Discriminator uses LSTM to distinguish real/imputed data and classify timepoints.
# - Training uses a custom Keras Model for alternating generator/discriminator updates.
# - Data is imputed and post-processed as in the original code.
