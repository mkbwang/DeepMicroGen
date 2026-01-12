import tensorflow as tf
import numpy as np
import pandas as pd
import os
import sys
import re
import itertools
from tensorflow import keras
import logging
from tensorflow.keras import layers, regularizers, initializers, Model, Input

tf.keras.backend.clear_session()

# SET ENV
# os.environ["CUDA_VISIBLE_DEVICES"] = "0"
# config = tf.ConfigProto()
# config.intra_op_parallelism_threads = 44
# config.inter_op_parallelism_threads = 44
# config.gpu_options.allow_growth=True
os.environ["KERAS_BACKEND"] = "tensorflow" 


# load the arguments
profiles_filename = sys.argv[1]
mask_filename = sys.argv[2]
learning_rate_input = float(sys.argv[3])
dropout_rate_input = float(sys.argv[4])
epochs_input = int(sys.argv[5])
pseudo_count = float(sys.argv[6])


# load data, row are features (taxa) and columns are samples at different time points
x_data = pd.read_csv(profiles_filename, index_col = 0)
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
# mask_data.columns = mask_data.columns.astype('int')
num_timepoint = len(mask_data.columns)
mask_vector = mask_data.values
mask_vector = mask_vector.reshape(-1, num_timepoint, 1)
mask_vector = mask_vector.astype('float32')

# get all the time points
timepoints = mask_data.columns.tolist()
time_list = []
for i in range(len(mask_data)) :
    time_list.extend(timepoints)

# create a one hot encoding for time points
time_df = pd.DataFrame({'month' : time_list})
time_label_input = pd.get_dummies(time_df['month'])
time_label_input = time_label_input.loc[:, time_list[0:num_timepoint]] # maintain original time order
pattern = r'-?\d+(?:\.\d+)?'
timelist = [re.findall(pattern, s) for s in time_label_input.columns]
timelist = [[float(n) for n in sublist] for sublist in timelist]
timelist = list(itertools.chain.from_iterable(timelist))
time_label = time_label_input.values
time_label = time_label.reshape(-1, num_timepoint, num_timepoint)
time_label = time_label.astype('float32')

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


def fc_bn(_x, _output, _training, _scope):
	with tf.name_scope(_scope):
		h1 = layers.Dense(_output, kernel_initializer=initializers.VarianceScaling(), kernel_regularizer=regularizers.l2(0.01))(_x)
		h2 = layers.BatchNormalization()(h1, training=_training)
		return h2

def softmax(x):
	e_x = np.exp(x - np.max(x))
	return e_x / e_x.sum()

# Build generator model
def build_generator(training):
	input_x = Input(shape=(num_timepoint, num_feature), name='input_x')
	cluster_inputs = [Input(shape=(num_timepoint, cluster_feature_num_list[i]), name=f'cluster_{i}') for i in range(len(cluster_df_list))]
	mask_input = Input(shape=(num_timepoint, 1), name='mask')
	timedecay_f_input = Input(shape=(num_timepoint, 1), name='timedecay_f')
	timedecay_b_input = Input(shape=(num_timepoint, 1), name='timedecay_b')
	
	# CNN layers for each cluster
	cluster_features = []
	for i, cluster_x in enumerate(cluster_inputs):
		cnn_1 = layers.Conv1D(16, 3, strides=1, padding='same', activation='relu')(cluster_x)
		cnn_1 = layers.Dropout(0.5)(cnn_1, training=training)
		cnn_1_maxpool = layers.MaxPooling1D(pool_size=1, strides=1, padding='same')(cnn_1)
		cnn_2 = layers.Conv1D(8, 3, strides=1, padding='same', activation='relu')(cnn_1_maxpool)
		cnn_2 = layers.Dropout(0.5)(cnn_2, training=training)
		cnn_2_maxpool = layers.MaxPooling1D(pool_size=1, strides=1, padding='same')(cnn_2)
		cluster_features.append(cnn_2_maxpool)
	
	# Concatenate cluster features
	cluster_cnn_feature = layers.Concatenate()(cluster_features) if len(cluster_features) > 1 else cluster_features[0]
	
	# Bidirectional RNN
	bi_rnn = layers.Bidirectional(layers.SimpleRNN(10, return_sequences=True), merge_mode=None)(cluster_cnn_feature)
	output_rnn_f = layers.TimeDistributed(layers.Dense(num_feature))(bi_rnn[0])
	output_rnn_b = layers.TimeDistributed(layers.Dense(num_feature))(bi_rnn[1])
	difference_fb = layers.Lambda(lambda x: tf.abs(x[0] - x[1]))([output_rnn_f, output_rnn_b])
	
	# Time decay forward
	timedecay_f_fc = layers.Dense(1, activation='relu')(timedecay_f_input)
	timedecay_f_fc = layers.Lambda(lambda x: tf.maximum(tf.zeros_like(x), -1 * x))(timedecay_f_fc)
	lamda_f = layers.Lambda(lambda x: tf.exp(x))(timedecay_f_fc)
	
	# Time decay backward
	timedecay_b_fc = layers.Dense(1, activation='relu')(timedecay_b_input)
	timedecay_b_fc = layers.Lambda(lambda x: tf.maximum(tf.zeros_like(x), -1 * x))(timedecay_b_fc)
	lamda_b = layers.Lambda(lambda x: tf.exp(x))(timedecay_b_fc)
	
	# Combine outputs
	x_estimated = layers.Lambda(lambda x: x[0] * x[1] + x[2] * x[3])([lamda_f, output_rnn_f, lamda_b, output_rnn_b])
	x_real_mask = layers.Lambda(lambda x: x[0] * x[1])([input_x, mask_input])
	x_estimated_mask = layers.Lambda(lambda x: x[0] * (1 - x[1]))([x_estimated, mask_input])
	x_imputed = layers.Add()([x_real_mask, x_estimated_mask])
	
	return Model(inputs=[input_x] + cluster_inputs + [mask_input, timedecay_f_input, timedecay_b_input], 
				 outputs=[x_estimated, x_imputed, x_real_mask, x_estimated_mask, difference_fb])

def build_discriminator():
	X_input = Input(shape=(num_timepoint, num_feature), name='discriminator_input')
	lstm = layers.LSTM(10, return_sequences=True)(X_input)
	sm_out = layers.Softmax()(fc_bn(lstm, num_timepoint, False, 'logits_label'))
	output_lstm2 = layers.TimeDistributed(layers.Dense(2))(lstm)
	logits = fc_bn(output_lstm2, 1, False, 'logits')
	predicted_value = layers.Activation('sigmoid')(logits)
	return Model(inputs=X_input, outputs=[predicted_value, logits, sm_out])

# Build models
generator = build_generator(training=True)
discriminator = build_discriminator()

# Optimizers
optimizer_d = keras.optimizers.Adam(learning_rate=learning_rate_input)
optimizer_g = keras.optimizers.Adam(learning_rate=learning_rate_input)

# Training variables
num_discriminator_epoch = 5
num_generator_epoch = 1
num_epoch = epochs_input
min_loss = 100
keep_rate = dropout_rate_input
stop_count = 0

# Prepare input data
gen_inputs = [x] + cluster_df_list + [mask_vector, timeDecay_forward, timeDecay_backward]
imp_inputs = [x] + cluster_df_list + [mask_vector, timeDecay_forward, timeDecay_backward]

@tf.function
def train_discriminator(imputed_data, real_mask, estimated_mask, y_time):
	with tf.GradientTape() as tape:
		d_real_pred, d_real_logits, d_real_logits_label = discriminator(real_mask, training=True)
		d_fake_pred, d_fake_logits, d_fake_logits_label = discriminator(estimated_mask, training=True)
		d_real_loss = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=tf.ones_like(d_real_logits), logits=d_real_logits))
		d_fake_loss = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=tf.zeros_like(d_fake_logits), logits=d_fake_logits))
		time_class_loss = tf.reduce_mean(-tf.reduce_sum(y_time * tf.math.log(d_real_logits_label + 1e-10), axis=1))
		d_loss = d_real_loss + d_fake_loss + time_class_loss
	d_grads = tape.gradient(d_loss, discriminator.trainable_variables)
	optimizer_d.apply_gradients(zip(d_grads, discriminator.trainable_variables))
	return d_loss

@tf.function
def train_generator(x_data, real_mask, y_time):
	with tf.GradientTape() as tape:
		x_estimated, x_imputed, x_real_mask, x_estimated_mask, difference_fb = generator(x_data, training=True)
		d_fake_pred, d_fake_logits, _ = discriminator(x_estimated_mask, training=True)
		gen_loss = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=tf.ones_like(d_fake_logits), logits=d_fake_logits))
		masked_reconstruction_loss = tf.reduce_mean(tf.abs(x_real_mask - x_estimated * real_mask))
		consistency_loss = tf.reduce_mean(difference_fb)
		g_loss = gen_loss + masked_reconstruction_loss + consistency_loss
	g_grads = tape.gradient(g_loss, generator.trainable_variables)
	optimizer_g.apply_gradients(zip(g_grads, generator.trainable_variables))
	return g_loss, masked_reconstruction_loss, consistency_loss

# Training loop
for i in range(10):
	x_estimated, x_imputed, x_real_mask, x_estimated_mask, difference_fb = generator(gen_inputs, training=True)

for epoch in range(num_epoch):
	for _ in range(num_discriminator_epoch):
		x_estimated, imputed_dataset, x_real_mask, x_estimated_mask, _ = generator(imp_inputs, training=False)
		d_loss = train_discriminator(imputed_dataset, x_real_mask, x_estimated_mask, time_label)
	
	for _ in range(num_generator_epoch):
		x_estimated, imputed_dataset, x_real_mask, x_estimated_mask, difference_fb = generator(gen_inputs, training=False)
		g_loss, r_loss, c_loss = train_generator(gen_inputs, mask_vector, time_label)
	
	if epoch % 10 == 0:
		print(f'Epoch: {epoch}, g_loss: {g_loss:.6f}, r_loss: {r_loss:.6f}, c_loss: {c_loss:.6f}, d_loss: {d_loss:.6f}')
		if min_loss > r_loss:
			min_loss = r_loss
			stop_count = 0
			final_imputed_dataset = imputed_dataset.numpy()
	
	stop_count += 1
	if stop_count == 1000:
		break

# Save results
imputed_dataset_reshape = final_imputed_dataset.reshape(-1, num_feature)
imputed_dataset_reshape_df = pd.DataFrame(imputed_dataset_reshape)
imputed_dataset_reshape_df.columns = x_data.columns
imputed_dataset_reshape_df.index = x_data.index
imputed_dataset_reshape_df = imputed_dataset_reshape_df.T
imputed_dataset_reshape_df.to_csv("imputed_dataset_from_DeepMicroGen_clr.csv", mode="w", index=True)

## what is happening below?
imputed_dataset_reshape_df_scaled = softmax(imputed_dataset_reshape_df.values)
imputed_dataset_reshape_df_scaled = pd.DataFrame(imputed_dataset_reshape_df_scaled, columns=imputed_dataset_reshape_df.columns, index=imputed_dataset_reshape_df.index)

sample_list = imputed_dataset_reshape_df_scaled.columns
for sample in sample_list:
	for j in range(len(imputed_dataset_reshape_df_scaled)):
		if imputed_dataset_reshape_df_scaled.iloc[j][sample] < pseudo_count:
			imputed_dataset_reshape_df_scaled.iloc[j][sample] = 0

for sample in sample_list:
	tmp_diff = 1 - imputed_dataset_reshape_df_scaled[sample].sum()
	tmp_sample = imputed_dataset_reshape_df_scaled[sample]
	non_zero_count = len(tmp_sample[tmp_sample != 0.0])
	add_pseudo = tmp_diff / non_zero_count
	for j in range(len(tmp_sample)):
		if imputed_dataset_reshape_df_scaled.iloc[j][sample] != 0.0:
			imputed_dataset_reshape_df_scaled.iloc[j][sample] += add_pseudo

imputed_dataset_reshape_df_scaled.to_csv("imputed_dataset_from_DeepMicroGen_scaled.csv", mode="w", index=True)
