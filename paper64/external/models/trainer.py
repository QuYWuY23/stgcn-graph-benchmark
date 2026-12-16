"""Adapt the author trainer's TF graph construction to an explicit adjacency."""
from typing import NamedTuple

import tensorflow as tf

from models.base_model import build_model


class TrainingGraph(NamedTuple):
    inputs: tf.Tensor
    keep_prob: tf.Tensor
    loss: tf.Tensor
    prediction: tf.Tensor
    global_steps: tf.Variable
    learning_rate: tf.Tensor
    gradients: tuple
    train_op: tf.Operation


def build_training_graph(adjacency, blocks, args, train_window_count):
    """Build the model and optimizer. The caller owns data, evaluation and saves."""
    inputs = tf.placeholder(
        tf.float32, [None, args.n_his + 1, args.n_route, 1], name='data_input'
    )
    keep_prob = tf.placeholder(tf.float32, name='keep_prob')
    loss, prediction = build_model(
        inputs, args.n_his, args.ks, args.kt, blocks, keep_prob, adjacency
    )
    tf.summary.scalar('train_loss', loss)
    tf.summary.scalar('copy_loss', tf.add_n(tf.get_collection('copy_loss')))

    global_steps = tf.Variable(0, trainable=False)
    epoch_steps = (train_window_count + args.batch_size - 1) // args.batch_size
    learning_rate = tf.train.exponential_decay(
        args.lr, global_steps, decay_steps=5 * epoch_steps, decay_rate=0.7, staircase=True
    )
    tf.summary.scalar('learning_rate', learning_rate)
    if args.opt == 'RMSProp':
        optimizer = tf.train.RMSPropOptimizer(learning_rate)
    elif args.opt == 'ADAM':
        optimizer = tf.train.AdamOptimizer(learning_rate)
    else:
        raise ValueError('Unknown optimizer: ' + args.opt)
    step_op = tf.assign_add(global_steps, 1)
    with tf.control_dependencies([step_op]):
        grads_and_vars = optimizer.compute_gradients(loss)
        train_op = optimizer.apply_gradients(grads_and_vars)
    return TrainingGraph(
        inputs, keep_prob, loss, prediction, global_steps,
        learning_rate, tuple(grad for grad, _ in grads_and_vars), train_op
    )
