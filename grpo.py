import torch
import math
import torch.nn as nn 
from torch.nn.functional import softmax, log_softmax, silu
from einops import einsum, rearrange, repeat
import matplotlib.pyplot as plt
from tqdm import tqdm
import copy
import random
from random import randint


def tstr(x: torch.Tensor) -> str:
    return "[" + ", ".join(f"{x[i]:.3f}" for i in range(x.shape[0])) + "]"


def gen_prompts(N=10):
    res = []
    gt = []
    for i in range(N):
        s = set()
        while len(s) < 3:
            s.add(randint(0, 4))
        l = list(s)
        random.shuffle(l)
        res.append(l)
        gt.append(sorted(s))
    return res, gt


class Reward:
    @staticmethod
    def get_reward(prompt, pred):
        assert len(prompt) == len(pred)
        a = Reward.sort_distance(prompt, pred)
        b = Reward.sort_inclusion(prompt, pred)
        c = Reward.sort_ordering(prompt, pred)
        #print('rewards', a, b, c)
        return a + b + c
    @staticmethod
    def sort_distance(prompt, pred):
        gt = sorted(prompt)
        return sum(1 for x,y in zip(gt, pred) if x == y)
    @staticmethod
    def sort_inclusion(prompt, pred):
        inclusion = sum([1 for i in prompt if i in pred])
        return inclusion
    @staticmethod
    def sort_ordering(prompt, pred):
        return sum(1 for x,y in zip(pred, pred[1:]) if x < y)



class Network(nn.Module):
    def __init__(self, vocab_size, edim, length):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, edim)
        self.encode_weights = nn.Parameter(torch.randn(length, edim, edim)/math.sqrt(edim))
        self.decode_weights = nn.Parameter(torch.randn(length, edim, edim)/math.sqrt(edim))
    def forward(self, prompts):
        embeddings = self.embedding(prompts)
        encoded = einsum(embeddings, self.encode_weights, 'b p v, p v d -> b d')
        activations = silu(encoded)
        decoded = einsum(activations, self.decode_weights, 'b d, p d v -> b p v')
        return einsum(decoded, self.embedding.weight, 'b p d, v d -> b p v')


class Model():
    def generate_preds(self, network, prompts, n_samples):
        logits = network(prompts)  # [b p v]
        #print('generate-logits', logits)
        batch_size = prompts.shape[0]
        flattened_logits = rearrange(logits, 'b p v -> (b p) v')
        #print('generate-flattened_logits', flattened_logits)
        flattened_preds = torch.multinomial(softmax(flattened_logits, dim=-1), n_samples, replacement=True)  # [b p n]
        #print('generate-flattened_preds', flattened_preds)
        preds = rearrange(flattened_preds, '(b p) n -> b n p', b=batch_size)
        return preds

    def compute_reward(self, prompts, preds):
        bs, n, pos = preds.shape
        rewards = torch.empty(bs, n, dtype=torch.float32)
        for i in range(bs):
            for j in range(n):
                rewards[i, j] = Reward.get_reward(prompts[i, :], preds[i, j, :])
        return rewards

    def compute_advantage(self, rewards, mode):
        if mode == 'reward':
            return rewards
        if mode == 'centered_reward':
            mean_reward = rewards.mean(dim=-1, keepdim=True)
            return rewards - mean_reward
        if mode == 'normalized_reward':
            mean_reward = rewards.mean(dim=-1, keepdim=True)
            std_reward = rewards.std(dim=-1, keepdim=True)
            return (rewards - mean_reward) / (std_reward + 1e-6)
        if mode == 'max_reward':
            max_reward = rewards.max(dim=-1, keepdim=True)[0]
            return torch.where(rewards == max_reward, rewards, torch.zeros_like(rewards))
        raise ValueError(f'Unknown reward mode: {mode}')

    def compute_log_probs(self, prompts, actions, model):
        logits = model(prompts)
        log_probs = log_softmax(logits, dim=-1)
        n = actions.shape[1]
        log_probs = repeat(log_probs, 'b p v -> b t p v', t=n)
        log_probs = log_probs.gather(dim=-1, index=actions.unsqueeze(-1)).squeeze(-1)
        return log_probs

    def compute_loss(self, log_probs, advantages, mode, old_log_probs=None):
        if mode == 'naive':
            return -einsum(log_probs, advantages, 'b t p, b t ->b t p').mean()
        if mode == 'unclipped':
            ratios = torch.exp(log_probs - old_log_probs)
            return -einsum(ratios, advantages, 'b t p, b t ->b t p').mean()
        if mode == 'clipped':
            eps = 0.01
            ratios = torch.exp(log_probs - old_log_probs)
            unclipped = einsum(ratios, advantages, 'b t p, b t ->b t p')
            clipped = einsum(ratios.clamp(1-eps, 1+eps), advantages, 'b t p, b t ->b t p')
            return -torch.minimum(unclipped, clipped).mean()

    def compute_kl_penalty(self, log_probs, old_log_probs):
        return (torch.exp(old_log_probs - log_probs) - (old_log_probs - log_probs) - 1).sum(dim=-1).mean()

    def test(self):
        network = Network(3, 10, 3)
        prompts = torch.tensor([[1, 0, 2]])
        print('prompts', prompts)

        preds = self.generate_preds(network, prompts, n_samples=10)
        print('preds', preds)

        rewards = self.compute_reward(prompts, preds)
        print('rewards', rewards)

        advantages = self.compute_advantage(rewards, mode='reward')
        print('advantages-reward', advantages)

        advantages = self.compute_advantage(rewards, mode='centered_reward')
        print('advantages-centered_reward', advantages)

        advantages = self.compute_advantage(rewards, mode='normalized_reward')
        print('advantages-normalized_reward', advantages)

        advantages = self.compute_advantage(rewards, mode='max_reward')
        print('advantages-max_reward', advantages)

        log_probs = self.compute_log_probs(prompts, preds, network)
        print('log_probs', log_probs)

        old_model = copy.deepcopy(network)
        old_log_probs = self.compute_log_probs(prompts, preds, old_model)
        print('old_log_probs', old_log_probs)

        loss = self.compute_loss(log_probs, advantages, mode='naive')
        print('loss-naive', loss)

        loss = self.compute_loss(log_probs, advantages, mode='unclipped', old_log_probs=old_log_probs)
        print('loss-clipped', loss)

        loss = self.compute_loss(log_probs, advantages, mode='clipped', old_log_probs=old_log_probs)
        print('loss-clipped', loss)

        kl_penalty = self.compute_kl_penalty(log_probs, old_log_probs)
        print('kl_penalty', kl_penalty)

    def pretrain(self, epochs=1):
        vocab_size = 5
        prompt_length = 3
        net = Network(vocab_size, 32, prompt_length)
        optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)

        for epoch in range(epochs):
            a,b = gen_prompts(10)
            prompts = torch.tensor(a)
            labels = torch.tensor(b)
            logits = net(prompts)
            loss = nn.CrossEntropyLoss()(logits.view(-1, vocab_size), labels.view(-1))
            print(f"Epoch {epoch+1}/{epochs}, Loss: {loss.item()}")
            preds = logits.argmax(dim=-1)
            print(f"Predictions: {preds}")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        return net

    def run_pg(self, 
        pretrain_epochs=10,
        epochs=100, 
        steps_per_epoch=10, 
        compute_ref_model_period=10, 
        n_samples=10,
        advantage_mode='reward',
        loss_mode='naive',
        kl_penalty_weight=0.0):

        image_path = f'./pg_{advantage_mode}_{loss_mode}.png'
        log_path = f'./pg_{advantage_mode}_{loss_mode}.log'
        prompts = torch.tensor([[1, 0, 2], [3,2,4], [1,2,3], [1,3,4], [0,2,3]])
        vocab_size = prompts.max() + 1
        prompt_length = prompts.shape[1]
        #net = Network(vocab_size, 10, prompt_length)
        net = self.pretrain(pretrain_epochs) # Pretrain for 10 epochs
        optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)

        records = []
        ref_log_probs = None
        ref_model = None
        old_log_probs = None
        out = open(log_path, 'w')

        for epoch in tqdm(range(epochs)):
            if kl_penalty_weight > 0:
                if epoch % compute_ref_model_period == 0:
                    ref_model = copy.deepcopy(net)

            a, b = gen_prompts(5)
            prompts = torch.tensor(a)

            preds = self.generate_preds(net, prompts, n_samples)
            rewards = self.compute_reward(prompts, preds)
            advantages = self.compute_advantage(rewards, advantage_mode)
            if kl_penalty_weight > 0:
                with torch.no_grad():
                    ref_log_probs = self.compute_log_probs(prompts, preds, ref_model)
            if loss_mode != 'naive':
                with torch.no_grad():
                    old_log_probs = self.compute_log_probs(prompts, preds, net)

            for step in range(steps_per_epoch):
                log_probs = self.compute_log_probs(prompts, preds, net)
                loss = self.compute_loss(log_probs, advantages, loss_mode, old_log_probs)
                if kl_penalty_weight > 0:
                    loss += kl_penalty_weight * self.compute_kl_penalty(log_probs, ref_log_probs)

                self.print_information(epoch, step, loss, prompts, rewards, preds, log_probs, advantages, out)
                global_step = epoch * steps_per_epoch + step
                records.append({"epoch": epoch, "step": global_step, "loss": loss.item(), "mean_reward": rewards.mean().item()})

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            
        out.close()
        self.plot(records, image_path)

    def print_information(self, epoch: int, step: int, loss: torch.Tensor, prompts: torch.Tensor, rewards: torch.Tensor, responses: torch.Tensor, log_probs: torch.Tensor, deltas: torch.Tensor, out):
        print(f"epoch = {epoch}, step = {step}, loss = {loss:.3f}, reward = {rewards.mean():.3f}", file=out)
        if epoch % 1 == 0 and step % 5 == 0:
            for batch in range(prompts.shape[0]):
                print(f"  prompt = {prompts[batch, :]}", file=out)
                for trial in range(responses.shape[1]):
                    print(f"    response = {responses[batch, trial, :]}, log_probs = {tstr(log_probs[batch, trial])}, reward = {rewards[batch, trial]}, delta = {deltas[batch, trial]:.3f}", file=out)


    def plot(self, records, image_path):
                # Plot step versus loss and reward in two subplots
        steps = [r["step"] for r in records]
        losses = [r["loss"] for r in records]
        rewards = [r["mean_reward"] for r in records]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

        # Loss subplot
        ax1.plot(steps, losses)
        ax1.set_xlabel("Step")
        ax1.set_ylabel("Train Loss")
        ax1.set_title("Train Loss")

        # Reward subplot
        ax2.plot(steps, rewards)
        ax2.set_xlabel("Step")
        ax2.set_ylabel("Mean Reward")
        ax2.set_title("Mean Reward")

        plt.tight_layout()
        plt.savefig(image_path)
        plt.close()




if __name__ == '__main__':
    torch.manual_seed(0)
    m = Model()
    #m.test()
    #m.pretrain(epochs=100)
    m.run_pg(pretrain_epochs=30, advantage_mode='centered_reward', loss_mode='naive', kl_penalty_weight=0.01)

