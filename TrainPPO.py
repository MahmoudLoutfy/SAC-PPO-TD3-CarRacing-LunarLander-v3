import os
import argparse
import gymnasium as gym

import cv2
import numpy as np
import tensorflow.compat.v1 as tf
tf.disable_eager_execution()
from collections import deque
from multiprocessing import Process, Pipe
import scipy.signal
import re
import shutil
import wandb # Import wandb
from moviepy.editor import VideoFileClip

# --- WandB Configuration ---
WANDB_PROJECT = "LunarLander-PPO"
WANDB_ENTITY = None # Replace with your entity name if needed
# ---------------------------

# Environment name updated to v3
env_name = "LunarLander-v3"
# The 'from . import VecEnv, CloudpickleWrapper' is an internal import
# that usually belongs to a specific library structure (like baselines).
# For a standalone script, we will assume you have these classes or
# replace them with standard multiprocessing/gym constructs.
# Since the provided SubprocVecEnv class seems to contain them, we'll
# make a minimal replacement for demonstration:
from abc import ABC, abstractmethod
import numpy as np

def tile_images(img_nhwc):
  """
  Tile N images into one big PxQ image
  (P,Q) are chosen to be as close as possible, and if N
  is square, then P=Q.

  input: img_nhwc, list or array of images, ndim=4 once turned into array
    n = batch index, h = height, w = width, c = channel
  returns:
    bigim_HWc, ndarray with ndim=3
  """
  img_nhwc = np.asarray(img_nhwc)
  N, h, w, c = img_nhwc.shape
  H = int(np.ceil(np.sqrt(N)))
  W = int(np.ceil(float(N)/H))
  img_nhwc = np.array(list(img_nhwc) + [img_nhwc[0]*0 for _ in range(N, H*W)])
  img_HWhwc = img_nhwc.reshape(H, W, h, w, c)
  img_HhWwc = img_HWhwc.transpose(0, 2, 1, 3, 4)
  img_Hh_Ww_c = img_HhWwc.reshape(H*h, W*w, c)
  return img_Hh_Ww_c


class AlreadySteppingError(Exception):
  """
  Raised when an asynchronous step is running while
  step_async() is called again.
  """

  def __init__(self):
    msg = 'already running an async step'
    Exception.__init__(self, msg)


class NotSteppingError(Exception):
  """
  Raised when an asynchronous step is not running but
  step_wait() is called.
  """

  def __init__(self):
    msg = 'not running an async step'
    Exception.__init__(self, msg)


class VecEnv(ABC):
  """
  An abstract asynchronous, vectorized environment.
  Used to batch data from multiple copies of an environment, so that
  each observation becomes an batch of observations, and expected action is a batch of actions to
  be applied per-environment.
  """
  closed = False
  viewer = None
  def __init__(self, num_envs, observation_space, action_space):
    self.num_envs = num_envs
    self.observation_space = observation_space
    self.action_space = action_space

  @abstractmethod
  def reset(self):
    """
    Reset all the environments and return an array of
    observations, or a dict of observation arrays.

    If step_async is still doing work, that work will
    be cancelled and step_wait() should not be called
    until step_async() is invoked again.
    """
    pass

  @abstractmethod
  def step_async(self, actions):
    """
    Tell all the environments to start taking a step
    with the given actions.
    Call step_wait() to get the results of the step.

    You should not call this if a step_async run is
    already pending.
    """
    pass

  @abstractmethod
  def step_wait(self):
    """
    Wait for the step taken with step_async().

    Returns (obs, rews, dones, infos):
    - obs: an array of observations, or a dict of
        arrays of observations.
    - rews: an array of rewards
    - dones: an array of "episode done" booleans
    - infos: a sequence of info objects
    """
    pass

  def close_extras(self):
    """
    Clean up the extra resources, beyond what's in this base class.
    Only runs when not self.closed.
    """
    pass

  def close(self):
    if self.closed:
      return
    if self.viewer is not None:
      self.viewer.close()
    self.close_extras()
    self.closed = True

  def step(self, actions):
    """
    Step the environments synchronously.

    This is available for backwards compatibility.
    """
    self.step_async(actions)
    return self.step_wait()

  def render(self, mode='human'):
    imgs = self.get_images()
    bigimg = tile_images(imgs)
    if mode == 'human':
      self.get_viewer().imshow(bigimg)
      return self.get_viewer().isopen
    elif mode == 'rgb_array':
      return bigimg
    else:
      raise NotImplementedError

  def get_images(self):
    """
    Return RGB images from each environment
    """
    raise NotImplementedError

  @property
  def unwrapped(self):
    if isinstance(self, VecEnvWrapper):
      return self.venv.unwrapped
    else:
      return self

  def get_viewer(self):
    if self.viewer is None:
      from gym.envs.classic_control import rendering
      self.viewer = rendering.SimpleImageViewer()
    return self.viewer


class VecEnvWrapper(VecEnv):
  """
  An environment wrapper that applies to an entire batch
  of environments at once.
  """

  def __init__(self, venv, observation_space=None, action_space=None):
    self.venv = venv
    VecEnv.__init__(self,
            num_envs=venv.num_envs,
            observation_space=observation_space or venv.observation_space,
            action_space=action_space or venv.action_space)

  def step_async(self, actions):
    self.venv.step_async(actions)

  @abstractmethod
  def reset(self):
    pass

  @abstractmethod
  def step_wait(self):
    pass

  def close(self):
    return self.venv.close()

  def render(self, mode='human'):
    return self.venv.render(mode=mode)

  def get_images(self):
    return self.venv.get_images()

class CloudpickleWrapper(object):
  """
  Uses cloudpickle to serialize contents (otherwise multiprocessing tries to use pickle)
  """

  def __init__(self, x):
    self.x = x

  def __getstate__(self):
    import cloudpickle
    return cloudpickle.dumps(self.x)

  def __setstate__(self, ob):
    import pickle
    self.x = pickle.loads(ob)

# Your existing utility functions (FrameStack, discount, compute_returns, compute_gae, worker, SubprocVecEnv)
# remain largely the same, but I'll include the relevant ones for completeness and context.

class FrameStack():
    def __init__(self, initial_frame, stack_size=4, preprocess_fn=None):
        self.frame_stack = deque(maxlen=stack_size)
        self.preprocess_fn = preprocess_fn if preprocess_fn else lambda x: x
        
        # Process the first frame
        processed_frame = self.preprocess_fn(initial_frame)
        
        # Fill the stack with the first frame
        for _ in range(stack_size):
            self.frame_stack.append(processed_frame)
            
        self.state = self._compute_state()

    def add_frame(self, frame):
        self.frame_stack.append(self.preprocess_fn(frame))
        self.state = self._compute_state()

    def get_state(self):
        return self.state

    def _compute_state(self):
        # Check dimensionality of the stored frames
        # If frames are 2D (Images), e.g., (84, 84)
        if self.frame_stack[0].ndim > 1:
            return np.stack(self.frame_stack, axis=-1) # Returns (84, 84, 4)
        
        # If frames are 1D (Vectors), e.g., (8,)
        else:
            return np.concatenate(self.frame_stack, axis=0) # Returns (32,)
        
def discount(x, gamma):
  return scipy.signal.lfilter([1], [1, -gamma], x[::-1], axis=0)[::-1]

def compute_v_and_adv(rewards, values, bootstrapped_value, gamma, lam=1.0):
  rewards = np.array(rewards)
  values = np.array(list(values) + [bootstrapped_value])
  v = discount(np.array(list(rewards) + [bootstrapped_value]), gamma)[:-1]
  delta = rewards + gamma * values[1:] - values[:-1]
  adv = discount(delta, gamma * lam)
  return v, adv

def compute_returns(rewards, bootstrap_value, terminals, gamma):
  returns = []
  R = bootstrap_value
  for i in reversed(range(len(rewards))):
    R = rewards[i] + (1.0 - terminals[i]) * gamma * R
    returns.append(R)
  returns = reversed(returns)
  return np.array(list(returns))


def compute_gae(rewards, values, bootstrap_values, terminals, gamma, lam):
  values = np.vstack((values, [bootstrap_values]))

  # Compute delta
  deltas = []
  for i in reversed(range(len(rewards))):
    # The original code's V = rewards[i] + (1.0 - terminals[i]) * gamma * values[i + 1] seems to have a shape issue if N>1.
    # This implementation assumes rewards, values, and terminals are shaped [T, N] or similar,
    # where the loop iterates over T. We assume they've been correctly shaped by the caller.
    # Given how it's called in train():
    # rewards: [T, N], values: [T, N], bootstrap_values: [N], terminals: [T, N]
    # values[i+1] is of shape [N] (the bootstrap values for the last step or the next value estimate)
    
    # Original: V = rewards[i] + (1.0 - terminals[i]) * gamma * values[i + 1]
    # The value calculation here is correct for GAE in a vectorized environment if values[i] is V(s_i)
    # and values[i+1] is V(s_{i+1})
    V = rewards[i] + (1.0 - terminals[i]) * gamma * values[i + 1]
    delta = V - values[i]
    deltas.append(delta)
  deltas = np.array(list(reversed(deltas)))

  # Compute gae
  # This part seems to have an issue when N > 1, as A is calculated from deltas[-1, :], which is shape [N].
  # Then A is updated in a loop: A = deltas[i] + (1.0 - terminals[i]) * gamma * lam * A
  # If deltas[i] and terminals[i] are shape [N], this is fine.
  # The original implementation seems to assume `deltas` has shape [T, N] after the reversal, and that
  # the GAE calculation is performed in a vectorized manner over the N environments.

  A = deltas[-1, :] # A should be shape [N] here for the last timestep
  advantages = [A]
  for i in reversed(range(len(deltas) - 1)):
    # Assumes deltas[i], terminals[i], and A are all shape [N]
    A = deltas[i] + (1.0 - terminals[i]) * gamma * lam * A
    advantages.append(A)
  advantages = reversed(advantages)

  return np.array(list(advantages))

def worker(remote, parent_remote, env_fn_wrapper):
  # ... (Your existing worker implementation) ...
  parent_remote.close()
  env = env_fn_wrapper.x()
  try:
    while True:
      cmd, data = remote.recv()
      if cmd == 'step':
        # CarRacing-v3 step returns (observation, reward, terminated, truncated, info)
        ob, reward, terminated, truncated, info = env.step(data)
        done = terminated or truncated 
        
        # Check for reset condition
        if done:
          # Reset returns (ob, info) in Gymnasium
          ob, _ = env.reset() 
          
        # Send the required data back
        remote.send((ob, reward, done, info))
        
      elif cmd == 'reset':
        # Reset returns (ob, info) in Gymnasium
        ob, _ = env.reset()
        remote.send(ob)
        
      # ... (rest of the commands: 'render', 'close', 'get_spaces') ...
      
      elif cmd == 'render':
        remote.send(env.render())
      
      elif cmd == 'close':
        remote.close()
        break
      
      elif cmd == 'get_spaces':
        remote.send((env.observation_space, env.action_space))
      
      else:
        raise NotImplementedError

  except KeyboardInterrupt:
    print('SubprocVecEnv worker: got KeyboardInterrupt')
  
  # --- ADD NEW EXCEPTION HANDLING BLOCK ---
  except Exception as e:
    import traceback
    # Print the error that caused the crash
    print(f"\n{'='*50}")
    print(f"!!! CRITICAL WORKER CRASH IN SUBPROCESS !!!")
    print(f"Error: {e}")
    traceback.print_exc()
    print(f"{'='*50}\n")
    # Ensure the pipe is closed to acknowledge termination
    remote.close()
    # Raise the error to terminate the worker process
    raise e
    
  finally:
    env.close()

class SubprocVecEnv(VecEnv):
  # ... (Your existing SubprocVecEnv implementation) ...
  """
  VecEnv that runs multiple environments in parallel in sub-processes and communicates with them via pipes.
  Recommended to use when num_envs > 1 and step() can be a bottleneck.
  """
  def __init__(self, env_fns, spaces=None):
    """
    Arguments:

    env_fns: iterable of callables - functions that create environments to run in subprocesses. Need to be cloud-pickleable
    """
    self.waiting = False
    self.closed = False
    nenvs = len(env_fns)
    self.remotes, self.work_remotes = zip(*[Pipe() for _ in range(nenvs)])
    self.ps = [Process(target=worker, args=(work_remote, remote, CloudpickleWrapper(env_fn)))
            for (work_remote, remote, env_fn) in zip(self.work_remotes, self.remotes, env_fns)]
    for p in self.ps:
      p.daemon = True 
      p.start()
    for remote in self.work_remotes:
      remote.close()

    self.remotes[0].send(('get_spaces', None))
    observation_space, action_space = self.remotes[0].recv()
    self.viewer = None
    VecEnv.__init__(self, len(env_fns), observation_space, action_space)

  def step_async(self, actions):
    self._assert_not_closed()
    for remote, action in zip(self.remotes, actions):
      remote.send(('step', action))
    self.waiting = True

  def step_wait(self):
    self._assert_not_closed()
    results = [remote.recv() for remote in self.remotes]
    self.waiting = False
    obs, rews, dones, infos = zip(*results)
    return np.stack(obs), np.stack(rews), np.stack(dones), infos

  def reset(self):
    self._assert_not_closed()
    for remote in self.remotes:
      remote.send(('reset', None))
    return np.stack([remote.recv() for remote in self.remotes])

  def close_extras(self):
    self.closed = True
    if self.waiting:
      for remote in self.remotes:
        remote.recv()
    for remote in self.remotes:
      remote.send(('close', None))
    for p in self.ps:
      p.join()

  def get_images(self):
    self._assert_not_closed()
    for pipe in self.remotes:
      pipe.send(('render', None))
    imgs = [pipe.recv() for pipe in self.remotes]
    return imgs

  def _assert_not_closed(self):
    assert not self.closed, "Trying to operate on a SubprocVecEnv after calling close()"

# ============================================================================
# IMPROVED POLICY GRAPH - Replace your existing PolicyGraph class
# ============================================================================

class PolicyGraph():
    """
    Universal Policy Graph: Handles both Image (CNN) and Vector (MLP) inputs.
    """
    def __init__(self, input_states, taken_actions,
                 num_actions, action_min, action_max, scope_name,
                 initial_mean_factor=0.1, clip_action_space=False):

        with tf.variable_scope(scope_name):
            
            # ---------------------------------------------------------
            # DYNAMIC ARCHITECTURE SELECTION
            # ---------------------------------------------------------
            # Check if input is Image (Rank 4: Batch, H, W, C) or Vector (Rank 2: Batch, Features)
            shape = input_states.get_shape().as_list()
            
            if len(shape) == 4:
                # --- CNN FOR IMAGES (CarRacing) ---
                self.conv1 = tf.layers.conv2d(
                    input_states, filters=32, kernel_size=8, strides=4, 
                    activation=tf.nn.relu, padding="valid",
                    kernel_initializer=tf.orthogonal_initializer(gain=np.sqrt(2)), name="conv1")
                
                self.conv2 = tf.layers.conv2d(
                    self.conv1, filters=64, kernel_size=4, strides=2, 
                    activation=tf.nn.relu, padding="valid",
                    kernel_initializer=tf.orthogonal_initializer(gain=np.sqrt(2)), name="conv2")
                
                self.conv3 = tf.layers.conv2d(
                    self.conv2, filters=64, kernel_size=3, strides=1, 
                    activation=tf.nn.relu, padding="valid",
                    kernel_initializer=tf.orthogonal_initializer(gain=np.sqrt(2)), name="conv3")
                
                self.features = tf.layers.flatten(self.conv3, name="flatten")
            else:
                # --- MLP FOR VECTORS (LunarLander) ---
                # No convolutions, just pass the flat input forward
                self.features = tf.layers.flatten(input_states, name="flatten_vector")
                
                # Optional: Add an extra dense layer for vector envs to increase capacity
                self.features = tf.layers.dense(
                    self.features, 256, activation=tf.nn.relu,
                    kernel_initializer=tf.orthogonal_initializer(gain=np.sqrt(2)), name="fc_vector_1")

            # ---------------------------------------------------------
            # SHARED HEADS
            # ---------------------------------------------------------
            
            # Shared fully connected layer
            self.fc_shared = tf.layers.dense(
                self.features, 512, activation=None,
                kernel_initializer=tf.orthogonal_initializer(gain=np.sqrt(2)),
                name="fc_shared"
            )
            self.fc_shared = tf.nn.relu(self.fc_shared)

            # Policy head: outputs action means
            self.action_mean = tf.layers.dense(
                self.fc_shared, num_actions,
                activation=tf.nn.tanh,
                kernel_initializer=tf.orthogonal_initializer(gain=0.01),
                name="action_mean"
            )
            
            # Scale tanh output to action space
            # NOTE: For LunarLanderContinuous, min is -1, max is 1.
            self.action_mean = action_min + \
                ((self.action_mean + 1.0) / 2.0) * (action_max - action_min)

            # Learnable log standard deviation
            self.action_logstd = tf.Variable(
                np.full((num_actions), np.log(0.5), dtype=np.float32),
                name="action_logstd"
            )

            # Value head
            self.value = tf.layers.dense(
                self.fc_shared, 1, activation=None,
                kernel_initializer=tf.orthogonal_initializer(gain=1.0),
                name="value"
            )

            # Action sampling
            self.action_normal = tf.distributions.Normal(
                self.action_mean, tf.exp(self.action_logstd), validate_args=True
            )
            self.sampled_action = tf.squeeze(self.action_normal.sample(1), axis=0)

            # Clip actions if requested
            if clip_action_space:
                num_envs = tf.shape(self.sampled_action)[0]
                # (Same clipping logic as your original code...)
                action_min_tile = tf.reshape(tf.tile(tf.convert_to_tensor(action_min, dtype=tf.float32), (num_envs,)), (num_envs, num_actions))
                action_max_tile = tf.reshape(tf.tile(tf.convert_to_tensor(action_max, dtype=tf.float32), (num_envs,)), (num_envs, num_actions))
                self.sampled_action = tf.clip_by_value(self.sampled_action, action_min_tile, action_max_tile)

            # Log probability
            self.action_log_prob = tf.reduce_sum(
                self.action_normal.log_prob(taken_actions),
                axis=-1, keepdims=True
            )
# ============================================================================
# COMPLETE FIXED PPO CLASS - Replace your existing PPO class with this
# ============================================================================

class PPO():
  """
  Fixed Proximal Policy Optimization model for CarRacing
  """

  def __init__(self, input_shape, num_actions, action_min, action_max,
                 epsilon=0.2, value_scale=0.5, entropy_scale=0.01,
                 model_name='PPO_Model',model_checkpoint=None):
        
    tf.reset_default_graph()
    self.step_idx = 0
    # DYNAMIC INPUT SHAPE: Handle both (84,84,4) and (8,)
    self.input_states_placeholder = tf.placeholder(
    tf.float32, shape=[None] + list(input_shape), name="input_state_placeholder")
    """
    Initialize PPO model with fixes
    """

    self.input_states = self.input_states_placeholder # Alias
        
    self.taken_actions_placeholder = tf.placeholder(
             shape=(None, num_actions), dtype=tf.float32, name="taken_action_placeholder")
    
    # Apply check_numerics for debugging
    self.input_states = tf.check_numerics(
      self.input_states_placeholder, "Invalid value for self.input_states")
    self.taken_actions = tf.check_numerics(
      self.taken_actions_placeholder, "Invalid value for self.taken_actions")
    
    # Build policy networks
    self.policy = PolicyGraph(
            self.input_states, self.taken_actions_placeholder, num_actions, action_min,
            action_max, "policy")
    self.policy_old = PolicyGraph(
            self.input_states, self.taken_actions_placeholder, num_actions, action_min,
            action_max, "policy_old")

    # Create placeholders for returns and advantages
    self.returns_placeholder = tf.placeholder(
      shape=(None,), dtype=tf.float32, name="returns_placeholder")
    self.advantage_placeholder = tf.placeholder(
      shape=(None,), dtype=tf.float32, name="advantage_placeholder")
    
    self.returns = tf.check_numerics(
      self.returns_placeholder, "Invalid value for self.returns")
    self.advantage = tf.check_numerics(
      self.advantage_placeholder, "Invalid value for self.advantage")

    # Calculate probability ratio
    self.prob_ratio = tf.exp(
      self.policy.action_log_prob - self.policy_old.action_log_prob)
    self.prob_ratio = tf.check_numerics(
      self.prob_ratio, "Invalid value for self.prob_ratio")

    # Clipped surrogate objective (Policy loss)
    adv = tf.expand_dims(self.advantage, axis=-1)
    self.policy_loss = -tf.reduce_mean(tf.minimum(
      self.prob_ratio * adv,
      tf.clip_by_value(self.prob_ratio, 1.0 - epsilon, 1.0 + epsilon) * adv))

    # Value loss WITH clipping (prevents value function from changing too fast)
    value_pred_clipped = self.policy_old.value + tf.clip_by_value(
      self.policy.value - self.policy_old.value, -epsilon, epsilon)
    value_losses = tf.squared_difference(tf.squeeze(self.policy.value), self.returns)
    value_losses_clipped = tf.squared_difference(tf.squeeze(value_pred_clipped), self.returns)
    self.value_loss = tf.reduce_mean(tf.maximum(value_losses, value_losses_clipped)) * value_scale

    # Entropy bonus (encourages exploration)
    self.entropy_loss = -tf.reduce_mean(tf.reduce_sum(
      self.policy.action_normal.entropy(), axis=-1)) * entropy_scale

    # Total loss
    self.loss = self.policy_loss + self.value_loss + self.entropy_loss

    # Get trainable parameters
    policy_params = tf.get_collection(
      tf.GraphKeys.TRAINABLE_VARIABLES, scope="policy/")
    policy_old_params = tf.get_collection(
      tf.GraphKeys.TRAINABLE_VARIABLES, scope="policy_old/")
    assert(len(policy_params) == len(policy_old_params))

    # Optimizer with GRADIENT CLIPPING
    self.learning_rate = tf.placeholder(
      shape=(), dtype=tf.float32, name="lr_placeholder")
    self.optimizer = tf.train.AdamOptimizer(learning_rate=self.learning_rate)
    
    # Compute gradients and clip them
    gradients, variables = zip(*self.optimizer.compute_gradients(
      self.loss, var_list=policy_params))
    gradients, self.grad_norm = tf.clip_by_global_norm(gradients, 0.5)
    self.train_step = self.optimizer.apply_gradients(zip(gradients, variables))

    # Update old policy parameters
    self.update_op = tf.group(
      [dst.assign(src) for src, dst in zip(policy_params, policy_old_params)])

    # Summaries
    tf.summary.scalar("loss_policy", self.policy_loss)
    tf.summary.scalar("loss_value", self.value_loss)
    tf.summary.scalar("loss_entropy", self.entropy_loss)
    tf.summary.scalar("loss", self.loss)
    tf.summary.scalar("grad_norm", self.grad_norm)
    
    for i in range(num_actions):
      tf.summary.scalar(f"taken_actions_{i}", 
              tf.reduce_mean(self.taken_actions[:, i]))
      tf.summary.scalar(f"policy.action_mean_{i}", 
              tf.reduce_mean(self.policy.action_mean[:, i]))
      tf.summary.scalar(f"policy.action_std_{i}", 
              tf.reduce_mean(tf.exp(self.policy.action_logstd[i])))
    
    tf.summary.scalar("prob_ratio", tf.reduce_mean(self.prob_ratio))
    tf.summary.scalar("returns", tf.reduce_mean(self.returns))
    tf.summary.scalar("advantage", tf.reduce_mean(self.advantage))
    tf.summary.scalar("value_mean", tf.reduce_mean(self.policy.value))
    tf.summary.scalar("learning_rate", self.learning_rate)
    
    self.summary_merged = tf.summary.merge_all()

    # Create session
    config = tf.ConfigProto()
    config.gpu_options.allow_growth = True
    self.sess = tf.Session(config=config)
    self.sess.run(tf.global_variables_initializer())
    
    # WandB logging
    wandb.config.update({
      "model_name": model_name,
      "epsilon": epsilon,
      "value_scale": value_scale,
      "entropy_scale": entropy_scale,
    })

    # Model directories
    self.model_name = model_name
    self.saver = tf.train.Saver(max_to_keep=5)
    self.model_dir = f"./models/{model_name}"
    self.log_dir = f"./logs/{model_name}"
    self.video_dir = f"./videos/{model_name}"
    
    """ # Handle checkpoints
    if model_checkpoint is None and os.path.isdir(self.model_dir):
      answer = input(f"{self.model_dir} exists. Continue (C) or Restart (R)? ")
      if answer.upper() == "C":
        model_checkpoint = tf.train.latest_checkpoint(self.model_dir)
      elif answer.upper() != "R":
        raise Exception(f"Model directory {self.model_dir} exists. Delete or rename.") """

    if model_checkpoint:
      self.step_idx = int(re.findall(r"[/\\]step\d+", model_checkpoint)[0][len("/step"):])
      self.saver.restore(self.sess, model_checkpoint)
      print(f"[INFO] Model restored from {model_checkpoint}")
      if wandb.run:
        wandb.log({"starting_step": self.step_idx}, step=self.step_idx)
    else:
      self.step_idx = 0
      for d in [self.model_dir, self.log_dir, self.video_dir]:
        if os.path.isdir(d):
          shutil.rmtree(d)
        os.makedirs(d)

    self.train_writer = tf.summary.FileWriter(self.log_dir, self.sess.graph)
  def _normalize_states(self, states):
        """Helper to normalize only if input is uint8 (Image)"""
        # If it's a list, convert to numpy
        if isinstance(states, list):
            states = np.array(states)
            
        # Only normalize if it looks like an image (uint8)
        if states.dtype == np.uint8:
            return states.astype(np.float32) / 255.0
        return states.astype(np.float32)

  def save(self):
    model_checkpoint = os.path.join(self.model_dir, f"step{self.step_idx}.ckpt")
    self.saver.save(self.sess, model_checkpoint)
    print(f"[INFO] Model saved to {model_checkpoint}")
    if wandb.run:
      artifact = wandb.Artifact(f"{self.model_name}-model", type="model")
      artifact.add_dir(self.model_dir)
      wandb.log_artifact(artifact)

  def train(self, states, taken_actions, returns, advantage, learning_rate):
    """Train with proper data normalization"""
    import numpy as np
    
    states = self._normalize_states(states)
    
    states = states.astype(np.float32)
    taken_actions = taken_actions.astype(np.float32)
    returns = returns.astype(np.float32)
    advantage = advantage.astype(np.float32)
    
    feed_dict = {
        self.input_states_placeholder: states,
        self.taken_actions_placeholder: taken_actions,
        self.returns_placeholder: returns,
        self.advantage_placeholder: advantage,
        self.learning_rate: learning_rate
    }
    
    r = self.sess.run(
      [self.summary_merged, self.train_step, self.loss, 
      self.policy_loss, self.value_loss, self.entropy_loss, self.grad_norm],
      feed_dict=feed_dict)
    
    summary_merged, _, loss, policy_loss, value_loss, entropy_loss, grad_norm = r
    self.train_writer.add_summary(summary_merged, self.step_idx)
    
    if wandb.run:
      wandb.log({
        "train/loss": loss,
        "train/policy_loss": policy_loss,
        "train/value_loss": value_loss,
        "train/entropy_loss": entropy_loss,
        "train/grad_norm": grad_norm,
        "train/learning_rate": learning_rate,
      }, step=self.step_idx)
    
    # Increment the global step counter
    self.step_idx += 1
    return r[2:]

  def predict(self, input_states, use_old_policy=False, greedy=False):
    """Predict with proper data normalization"""
    import numpy as np
    
    input_states = np.array(input_states)
    input_states = self._normalize_states(input_states)
    # CRITICAL: Normalize uint8 states
    """     if input_states.dtype == np.uint8:
      input_states = input_states.astype(np.float32) / 255.0
    else:
      input_states = input_states.astype(np.float32) """
    
    policy = self.policy_old if use_old_policy else self.policy
    action = policy.action_mean if greedy else policy.sampled_action
    return self.sess.run([action, policy.value], 
                             feed_dict={self.input_states_placeholder: input_states})

  def write_to_summary(self, name, value):
    summary = tf.Summary()
    summary.value.add(tag=name, simple_value=value)
    self.train_writer.add_summary(summary, self.step_idx)
    if wandb.run:
      wandb.log({name: value}, step=self.step_idx)

  def update_old_policy(self):
    self.sess.run(self.update_op)


def parse_arg():
    # ... (Your existing parse_arg implementation) ...
    parser = argparse.ArgumentParser(
        description="Trains an agent in a the LunarLander-v3 environment with proximal policy optimization")

    # Hyper-parameters
    parser.add_argument("--initial_lr", type=float, default=1e-4)
    parser.add_argument("--discount_factor", type=float, default=0.99)
    parser.add_argument("--gae_lambda", type=float, default=0.95)
    parser.add_argument("--ppo_epsilon", type=float, default=0.2)
    parser.add_argument("--value_scale", type=float, default=0.5)
    parser.add_argument("--entropy_scale", type=float, default=0.01)
    parser.add_argument("--horizon", type=int, default=256)
    parser.add_argument("--num_epochs", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--num_envs", type=int, default=8)

    # Training vars
    parser.add_argument("--wandb-project", type=str, default='LunarLander-PPO')
    # Use action="store_true" for boolean flags like --track
    parser.add_argument("--track", type=lambda x: (str(x).lower() == 'true'), default=True, help="Enable/Disable WandB tracking")
    parser.add_argument("--model_name", type=str, default='Lunarlander-v3_PPO')
    parser.add_argument("--env_name", type=str, default="LunarLander-v3", help="Environment name (e.g., LunarLanderContinuous-v2)")
    parser.add_argument("--save_interval", type=int, default=1000)
    parser.add_argument("--eval_interval", type=int, default=200)
    parser.add_argument("--record_episodes", type=bool, default=False)
    parser.add_argument("-restart", action="store_true")

    params = vars(parser.parse_args())
    return params


def rgb2grayscale(frame):
    # change to grayscale
    return np.dot(frame[..., 0:3], [0.299, 0.587, 0.114])


def normalize(frame):
    return frame / 255.0


def preprocess_frame(frame):
    # Ensure frame is a NumPy array
    frame = np.array(frame)

    # 1. VECTOR ENV (LunarLander)
    # If the frame is 1D (shape: (8,)) return immediately
    if frame.ndim == 1:
        return frame.astype(np.float32)

    # 2. IMAGE ENV (CarRacing)
    # convert to grayscale if 3 channels
    if frame.ndim == 3 and frame.shape[2] == 3:
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)

    # Crop and Resize ONLY if dimensions match CarRacing (96x96)
    if frame.shape[0] == 96 and frame.shape[1] == 96:
        frame = frame[:-12, 6:-6]
        frame = cv2.resize(frame, (84, 84), interpolation=cv2.INTER_AREA)

    return frame


def evaluate(model, test_env, discount_factor, frame_stack_size, make_video=False):
     # ... (Your existing evaluate implementation, with one minor update) ...
    total_reward = 0
    initial_frame, _ = test_env.reset(seed=0) # <-- Pass seed directly to reset()
    initial_frame = np.array(initial_frame)
    frame_stack = FrameStack(initial_frame, stack_size=frame_stack_size, preprocess_fn=preprocess_frame)
    rendered_frame = test_env.render() # CarRacing-v3 render returns the array directly
    values, rewards, dones = [], [], []
     # Video paths setup
    video_path_avi = None
    video_path_mp4 = None
    if make_video:
 # Define the temporary AVI path and the final MP4 path
        video_path_avi = os.path.join(model.video_dir, f"step{model.step_idx}.avi")
        video_path_mp4 = os.path.join(model.video_dir, f"step{model.step_idx}.mp4")
        video_writer = cv2.VideoWriter(video_path_avi, cv2.VideoWriter_fourcc(*"MPEG"), 30, (rendered_frame.shape[1], rendered_frame.shape[0]))

    while True:
 # Predict action given state: π(a_t | s_t; θ)
        state = frame_stack.get_state()
        action, value = model.predict(
            np.expand_dims(state, axis=0), greedy=False)
        frame, reward, terminated, truncated, _ = test_env.step(action[0])
        done = terminated or truncated # In v3, either terminated or truncated ends the episode
        rendered_frame = test_env.render()
        total_reward += reward
        dones.append(done)
        values.append(value)
        rewards.append(reward)
        frame_stack.add_frame(frame)
        if make_video:
            video_writer.write(cv2.cvtColor(rendered_frame, cv2.COLOR_RGB2BGR))
        if done:
            break

    if make_video:
        video_writer.release() # Release the VideoWriter lock
 
        print(f"[INFO] Converting {video_path_avi} to MP4...")
        try:
            clip = VideoFileClip(video_path_avi)
            # Use libx264 codec for reliable MP4 encoding
            clip.write_videofile(video_path_mp4, codec='libx264', fps=30, verbose=False, logger=None)
            clip.close()
            os.remove(video_path_avi) 
            print("[INFO] Conversion successful.")
        except Exception as e:
            print(f"[ERROR] Could not convert video: {e}. Logging AVI might fail.")
            # If conversion fails, fall back to the AVI path for logging (which will likely still error on WandB)
            video_path_mp4 = video_path_avi 
             # Log the MP4 file to WandB
        if wandb.run:
            wandb.log({"video": wandb.Video(video_path_mp4, fps=30, format="mp4")}, step=model.step_idx)

    # --- Return calculation remains the same ---
    # Note: compute_returns is defined for multiple environments, hence the transpose logic,
    # but here we are evaluating a single episode, so rewards and dones have shape [T]
    returns = compute_returns(np.transpose([rewards], [1, 0]), [0], np.transpose([dones], [1, 0]), discount_factor)
     # Squeeze the extra dimension added by transpose
    returns = np.squeeze(returns) 
    value_error = np.mean(np.square(np.array(values) - returns))
    return total_reward, value_error

def train(params, model_name, save_interval=1000, eval_interval=200,
          record_episodes=True, restart=False, max_steps=100000):

    # Initialize WandB
    wandb.init(project=WANDB_PROJECT, entity=WANDB_ENTITY, config=params, name=model_name, resume="allow")
    
    # 1. DETECT ENVIRONMENT
    env_name = params.get("env_name", "LunarLander-v3") 
    print(f"[INFO] Training on: {env_name}")
    
    # 2. DEFINE MAKE_ENV (Must be here to capture env_name)
    def local_make_env():
        return gym.make(env_name, continuous=True, render_mode='rgb_array')

    # 3. INSPECT SPACE
    test_env = local_make_env()
    
    # Training parameters
    initial_lr = params["initial_lr"]
    discount_factor = params["discount_factor"]
    gae_lambda = params["gae_lambda"]
    ppo_epsilon = params["ppo_epsilon"]
    value_scale = params["value_scale"]
    entropy_scale = params["entropy_scale"]
    horizon = params["horizon"]
    num_epochs = params["num_epochs"]
    batch_size = params["batch_size"]
    num_envs = params["num_envs"]

    def lr_scheduler(step_idx): 
        return initial_lr * 0.85 ** (step_idx // 10000)

    # 4. DYNAMIC SHAPE DETECTION
    raw_shape = test_env.observation_space.shape
    frame_stack_size = 4
    
    # Action space
    num_actions = test_env.action_space.shape[0]
    action_min = test_env.action_space.low
    action_max = test_env.action_space.high

    # Logic to determine input shape based on Image vs Vector
    if len(raw_shape) == 3:
        # Image: (H, W, C) -> Stacks on C -> (84, 84, 4)
        input_shape = (84, 84, frame_stack_size)
    else:
        # Vector: (N,) -> Concatenates -> (N * 4,)
        # Example: LunarLander is (8,). 8 * 4 = 32 features.
        input_shape = (raw_shape[0] * frame_stack_size, )

    print(f"[INFO] Detected Input Shape: {input_shape}")

    # Create model
    print("[INFO] Creating model")
    model = PPO(input_shape, num_actions, action_min, action_max,
                epsilon=ppo_epsilon,
                value_scale=value_scale, entropy_scale=entropy_scale,
                model_name=model_name)

    wandb.config.update({
        "initial_lr": initial_lr,
        "input_shape": input_shape,
        # ... other config updates
    })
    
    print("[INFO] Creating environments")
    # Use the local_make_env defined above
    envs = SubprocVecEnv([local_make_env for _ in range(num_envs)])

    initial_frames = envs.reset()
    # Ensure float conversion happens here
    initial_frames = [np.array(f, dtype=np.float32) for f in initial_frames]
    
    # Initialize FrameStacks
    frame_stacks = [FrameStack(initial_frames[i], stack_size=frame_stack_size,
                               preprocess_fn=preprocess_frame) for i in range(num_envs)]

    if restart and model.step_idx > 0:
        print(f"[INFO] Resuming training from step {model.step_idx}")
    print("[INFO] Training loop")
    while True:
        # While there are running environments
        if model.step_idx >= max_steps:
            print(f"[INFO] Reached max steps ({max_steps}). Training complete.")
            break
        states, taken_actions, values, rewards, dones = [], [], [], [], []
        total_env_rewards = np.zeros(num_envs)

        # Simulate game
        for _ in range(horizon):
            states_t = [frame_stacks[i].get_state() for i in range(num_envs)]
            
            # Predict
            actions_t, values_t = model.predict(states_t)

            # Step
            envs.step_async(actions_t)
            frames, rewards_t, dones_t, _ = envs.step_wait()
            
            # Rendering only needed for images/debugging, harmless for vector but slow
            # envs.get_images() 

            # Store
            states.append(states_t)
            taken_actions.append(actions_t)
            values.append(np.squeeze(values_t, axis=-1))
            rewards.append(rewards_t)
            dones.append(dones_t)
            
            total_env_rewards += rewards_t

            # Update FrameStacks
            for i in range(num_envs):
                if dones_t[i]:
                    wandb.log({"rollout/episode_reward": total_env_rewards[i]}, step=model.step_idx)
                    total_env_rewards[i] = 0
                    
                    # Reset stack with new initial frame from reset
                    frame_stacks[i] = FrameStack(frames[i], stack_size=frame_stack_size,
                                               preprocess_fn=preprocess_frame)
                else:
                    frame_stacks[i].add_frame(frames[i])

        # Calculate Advantages (GAE)
        states_last = [frame_stacks[i].get_state() for i in range(num_envs)]
        last_values = np.squeeze(model.predict(states_last)[1], axis=-1)

        advantages = compute_gae(rewards, values, last_values, dones, discount_factor, gae_lambda)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        returns = advantages + values
        
        # Flatten for PPO Update
        T = horizon
        N = num_envs
        
        # CRITICAL: Reshape logic handles both (T*N, 84, 84, 4) and (T*N, 32)
        states = np.array(states).reshape((T * N, *input_shape))
        
        taken_actions = np.array(taken_actions).reshape((T * N, num_actions))
        returns = returns.flatten()
        advantages = advantages.flatten()

        # Update Old Policy
        model.update_old_policy()
        
        # PPO Epochs
        for epoch in range(num_epochs):
            num_samples = len(states)
            indices = np.arange(num_samples)
            np.random.shuffle(indices)
            
            for i in range(int(np.ceil(num_samples / batch_size))):
                
                # Evaluate
                if model.step_idx % eval_interval == 0:
                    print(f"[INFO] Running evaluation at step {model.step_idx}...")
                    # Note: Ensure 'evaluate' function also uses the new FrameStack class!
                    avg_reward, value_error = evaluate(
                        model, test_env, discount_factor, frame_stack_size, make_video=record_episodes)
                    model.write_to_summary("eval/avg_reward", avg_reward)
                    print(f"[INFO] Evaluation: Avg Reward: {avg_reward:.2f}")

                if model.step_idx % save_interval == 0:
                    model.save()
                
                # Mini-batch
                begin = i * batch_size
                end = begin + batch_size
                if end > num_samples: end = None
                mb_idx = indices[begin:end]

                current_lr = lr_scheduler(model.step_idx)
                
                model.train(states[mb_idx], taken_actions[mb_idx],
                            returns[mb_idx], advantages[mb_idx],
                            learning_rate=current_lr)
                            
    # Clean up
    if wandb.run: wandb.finish()

if __name__ == "__main__":
    # Silence the logs of TF
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

    # Read the params from the cmd prmpt
    params = parse_arg()
    max_steps = 100000
    # Remove non-hyperparameters
    model_name = params["model_name"]
    del params["model_name"]
    save_interval = params["save_interval"]
    del params["save_interval"]
    eval_interval = params["eval_interval"]
    del params["eval_interval"]
    record_episodes = params["record_episodes"]
    del params["record_episodes"]
    restart = params["restart"]
    del params["restart"]
    
    # Check if WandB is installed and logged in
    try:
        if not wandb.api.api_key:
            print("WandB API key not found. Please run `wandb login`.")
    except Exception:
        pass # Ignore if there's no internet/wandb isn't fully set up yet

    train(params, model_name, save_interval=save_interval,
            eval_interval=eval_interval, record_episodes=record_episodes,
            restart=restart, max_steps=max_steps)