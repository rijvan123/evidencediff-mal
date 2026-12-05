# Project : EvidenceDiff-Mal: Diffusion-Based Generative Forensic Reconstruction for Incomplete and Anti-Forensic Malware Evidence
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/evidencediff-mal
# Archive : https://doi.org/10.5281/zenodo.24864945
# Licence : this file is third-party code under the Apache License, Version 2.0 (notice below); modifications are
#           released under the same licence. Copyright of the modifications (c) 2026 Rijvan Beg.
#
# Upstream: J. Yoon, J. Jordon, M. van der Schaar, "GAIN: Missing Data Imputation using Generative Adversarial Nets,"
#           ICML 2018. Code: https://github.com/jsyoon0823/GAIN, commit ed53e6d0be14a8d4ce35eff46449d4047bcb483e
#           (gain.py SHA-256 5dcb1e2a..., utils.py SHA-256 efa57237...).
# Modifications (Stage S6), each marked "S6:" below; the network, losses, hint mechanism, optimiser, noise and
# hyper-parameters are unchanged:
#   1. train and impute are separated: the networks are trained on the training evidence and then applied to each
#      test matrix, which is normalised with the training min-max parameters (no test data are used in training);
#   2. K imputations per test matrix are drawn from K independent noise draws (the generator's own noise input);
#   3. NumPy and TensorFlow seeds are set; tqdm progress bars are replaced by a log line every 1,000 iterations;
#   4. the utility functions used are copied from utils.py (unchanged) so that this file is self-contained;
#   5. rounding is applied, as upstream, to variables with fewer than 20 distinct observed training values, but only
#      when those values are integers (non-integer variables are not categorical codes).
#   6. divergence guard and stopping point: GAIN's adversarial training can diverge to non-finite losses, and close
#      to divergence the generator saturates. Every 50 iterations the mean reconstruction loss on observed training
#      cells (the MSE term of the generator loss) of the last 50 iterations is compared with the best so far, and the
#      trainable variables are saved when it improves; training stops at the first non-finite loss or after the
#      configured iterations, and the saved variables (lowest training reconstruction loss) are used. Only training
#      data enter this choice. The iteration used and the divergence point are reported.
#
# ------------------------------------------------------------------ upstream notice (gain.py and utils.py)
# coding=utf-8
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
'''GAIN function.
Date: 2020/02/28
Reference: J. Yoon, J. Jordon, M. van der Schaar, "GAIN: Missing Data
           Imputation using Generative Adversarial Nets," ICML, 2018.
Paper Link: http://proceedings.mlr.press/v80/yoon18a/yoon18a.pdf
Contact: jsyoon0823@gmail.com
'''
import time

import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()

import numpy as np


# ------------------------------------------------------------------ utils.py (unchanged copies)
def normalization(data, parameters=None):
  _, dim = data.shape
  norm_data = data.copy()
  if parameters is None:
    min_val = np.zeros(dim)
    max_val = np.zeros(dim)
    for i in range(dim):
      min_val[i] = np.nanmin(norm_data[:, i])
      norm_data[:, i] = norm_data[:, i] - np.nanmin(norm_data[:, i])
      max_val[i] = np.nanmax(norm_data[:, i])
      norm_data[:, i] = norm_data[:, i] / (np.nanmax(norm_data[:, i]) + 1e-6)
    norm_parameters = {'min_val': min_val, 'max_val': max_val}
  else:
    min_val = parameters['min_val']
    max_val = parameters['max_val']
    for i in range(dim):
      norm_data[:, i] = norm_data[:, i] - min_val[i]
      norm_data[:, i] = norm_data[:, i] / (max_val[i] + 1e-6)
    norm_parameters = parameters
  return norm_data, norm_parameters


def renormalization(norm_data, norm_parameters):
  min_val = norm_parameters['min_val']
  max_val = norm_parameters['max_val']
  _, dim = norm_data.shape
  renorm_data = norm_data.copy()
  for i in range(dim):
    renorm_data[:, i] = renorm_data[:, i] * (max_val[i] + 1e-6)
    renorm_data[:, i] = renorm_data[:, i] + min_val[i]
  return renorm_data


def rounding_columns(data_x):
  # S6: upstream rounding rule (fewer than 20 distinct observed values), restricted to integer-valued variables
  cols = []
  for i in range(data_x.shape[1]):
    temp = data_x[~np.isnan(data_x[:, i]), i]
    u = np.unique(temp)
    if len(u) < 20 and np.all(np.abs(u - np.round(u)) < 1e-6):
      cols.append(i)
  return cols


def xavier_init(size):
  in_dim = size[0]
  xavier_stddev = 1. / tf.sqrt(in_dim / 2.)
  return tf.random_normal(shape=size, stddev=xavier_stddev)


def binary_sampler(p, rows, cols):
  unif_random_matrix = np.random.uniform(0., 1., size=[rows, cols])
  binary_random_matrix = 1 * (unif_random_matrix < p)
  return binary_random_matrix


def uniform_sampler(low, high, rows, cols):
  return np.random.uniform(low, high, size=[rows, cols])


def sample_batch_index(total, batch_size):
  total_idx = np.random.permutation(total)
  batch_idx = total_idx[:batch_size]
  return batch_idx


# ------------------------------------------------------------------ gain.py
def gain(data_x, gain_parameters, test_list=(), n_draws=10, seed=0, log=print):
  '''Train GAIN on data_x (NaN = missing) and impute every matrix in test_list.

  Returns:
    - list of arrays, one per test matrix, each n_draws x n x dim (imputed, original scale)
    - dict with training information
  '''
  np.random.seed(seed)                     # S6: seeds
  tf.reset_default_graph()
  tf.set_random_seed(seed)
  # Define mask matrix
  data_m = 1 - np.isnan(data_x)

  # System parameters
  batch_size = gain_parameters['batch_size']
  hint_rate = gain_parameters['hint_rate']
  alpha = gain_parameters['alpha']
  iterations = gain_parameters['iterations']

  # Other parameters
  no, dim = data_x.shape

  # Hidden state dimensions
  h_dim = int(dim)

  # Normalization
  norm_data, norm_parameters = normalization(data_x)
  norm_data_x = np.nan_to_num(norm_data, 0)

  ## GAIN architecture
  X = tf.placeholder(tf.float32, shape=[None, dim])
  M = tf.placeholder(tf.float32, shape=[None, dim])
  H = tf.placeholder(tf.float32, shape=[None, dim])

  D_W1 = tf.Variable(xavier_init([dim * 2, h_dim]))  # Data + Hint as inputs
  D_b1 = tf.Variable(tf.zeros(shape=[h_dim]))
  D_W2 = tf.Variable(xavier_init([h_dim, h_dim]))
  D_b2 = tf.Variable(tf.zeros(shape=[h_dim]))
  D_W3 = tf.Variable(xavier_init([h_dim, dim]))
  D_b3 = tf.Variable(tf.zeros(shape=[dim]))  # Multi-variate outputs
  theta_D = [D_W1, D_W2, D_W3, D_b1, D_b2, D_b3]

  G_W1 = tf.Variable(xavier_init([dim * 2, h_dim]))
  G_b1 = tf.Variable(tf.zeros(shape=[h_dim]))
  G_W2 = tf.Variable(xavier_init([h_dim, h_dim]))
  G_b2 = tf.Variable(tf.zeros(shape=[h_dim]))
  G_W3 = tf.Variable(xavier_init([h_dim, dim]))
  G_b3 = tf.Variable(tf.zeros(shape=[dim]))
  theta_G = [G_W1, G_W2, G_W3, G_b1, G_b2, G_b3]

  def generator(x, m):
    inputs = tf.concat(values=[x, m], axis=1)
    G_h1 = tf.nn.relu(tf.matmul(inputs, G_W1) + G_b1)
    G_h2 = tf.nn.relu(tf.matmul(G_h1, G_W2) + G_b2)
    G_prob = tf.nn.sigmoid(tf.matmul(G_h2, G_W3) + G_b3)
    return G_prob

  def discriminator(x, h):
    inputs = tf.concat(values=[x, h], axis=1)
    D_h1 = tf.nn.relu(tf.matmul(inputs, D_W1) + D_b1)
    D_h2 = tf.nn.relu(tf.matmul(D_h1, D_W2) + D_b2)
    D_logit = tf.matmul(D_h2, D_W3) + D_b3
    D_prob = tf.nn.sigmoid(D_logit)
    return D_prob

  G_sample = generator(X, M)
  Hat_X = X * M + G_sample * (1 - M)
  D_prob = discriminator(Hat_X, H)

  D_loss_temp = -tf.reduce_mean(M * tf.log(D_prob + 1e-8) + (1 - M) * tf.log(1. - D_prob + 1e-8))
  G_loss_temp = -tf.reduce_mean((1 - M) * tf.log(D_prob + 1e-8))
  MSE_loss = tf.reduce_mean((M * X - M * G_sample) ** 2) / tf.reduce_mean(M)
  D_loss = D_loss_temp
  G_loss = G_loss_temp + alpha * MSE_loss

  D_solver = tf.train.AdamOptimizer().minimize(D_loss, var_list=theta_D)
  G_solver = tf.train.AdamOptimizer().minimize(G_loss, var_list=theta_G)

  # S6: divergence guard (snapshot and restore of the trainable variables)
  all_vars = theta_D + theta_G
  phs = [tf.placeholder(tf.float32, shape=v.shape) for v in all_vars]
  restore_ops = [tf.assign(v, p_) for v, p_ in zip(all_vars, phs)]

  cfg = tf.ConfigProto(intra_op_parallelism_threads=gain_parameters.get('threads', 2),
                       inter_op_parallelism_threads=1)
  sess = tf.Session(config=cfg)
  sess.run(tf.global_variables_initializer())

  t0 = time.time()
  snapshot, snap_it, diverged_at, best_mse, block_mse = None, 0, None, np.inf, 0.0
  for it in range(iterations):
    batch_idx = sample_batch_index(no, batch_size)
    X_mb = norm_data_x[batch_idx, :]
    M_mb = data_m[batch_idx, :]
    Z_mb = uniform_sampler(0, 0.01, batch_size, dim)
    H_mb_temp = binary_sampler(hint_rate, batch_size, dim)
    H_mb = M_mb * H_mb_temp
    X_mb = M_mb * X_mb + (1 - M_mb) * Z_mb
    _, D_loss_curr = sess.run([D_solver, D_loss_temp], feed_dict={M: M_mb, X: X_mb, H: H_mb})
    _, G_loss_curr, MSE_loss_curr = sess.run([G_solver, G_loss_temp, MSE_loss], feed_dict={X: X_mb, M: M_mb, H: H_mb})
    if not np.all(np.isfinite([D_loss_curr, G_loss_curr, MSE_loss_curr])):   # S6: divergence guard
      diverged_at = it + 1
      log(f"GAIN losses non-finite at iteration {diverged_at}")
      break
    block_mse += MSE_loss_curr
    if (it + 1) % 50 == 0:                  # S6: keep the variables with the lowest training reconstruction loss
      if block_mse / 50 < best_mse:
        best_mse, snapshot, snap_it = block_mse / 50, sess.run(all_vars), it + 1
      block_mse = 0.0
    if (it + 1) % 1000 == 0:                # S6: log line instead of tqdm
      log(f"GAIN it {it + 1}/{iterations} D {D_loss_curr:.4f} G {G_loss_curr:.4f} MSE {MSE_loss_curr:.5f} ({time.time() - t0:.0f}s)")
  train_s = time.time() - t0
  if snapshot is not None:                  # S6: restore the saved variables
    sess.run(restore_ops, feed_dict=dict(zip(phs, snapshot)))
    log(f"GAIN using the variables of iteration {snap_it} (training reconstruction loss {best_mse:.5f})")

  # S6: apply the trained generator to each test matrix (training normalisation), K noise draws each
  rcols = rounding_columns(data_x)
  outs = []
  for data_t in test_list:
    m_t = 1 - np.isnan(data_t)
    norm_t, _ = normalization(data_t, norm_parameters)
    norm_t = np.nan_to_num(norm_t, 0)
    draws = []
    for _ in range(n_draws):
      Z_mb = uniform_sampler(0, 0.01, data_t.shape[0], dim)
      X_mb = m_t * norm_t + (1 - m_t) * Z_mb
      imp = sess.run([G_sample], feed_dict={X: X_mb, M: m_t})[0]
      imp = m_t * norm_t + (1 - m_t) * imp
      imp = renormalization(imp, norm_parameters)
      if rcols:
        imp[:, rcols] = np.round(imp[:, rcols])
      draws.append(imp.astype(np.float32))
    outs.append(np.stack(draws))
  sess.close()
  info = {"train_s": round(train_s, 1), "iterations": iterations, "diverged_at": diverged_at,
          "iterations_used": snap_it, "best_train_mse": float(best_mse), "batch_size": batch_size, "hint_rate": hint_rate,
          "alpha": alpha, "h_dim": h_dim, "rounded_columns": len(rcols),
          "n_params": int(2 * (dim * 2 * h_dim + h_dim + h_dim * h_dim + h_dim + h_dim * dim + dim))}
  return outs, info
