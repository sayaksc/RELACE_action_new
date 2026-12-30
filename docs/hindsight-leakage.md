# What RELACE saw when scoring ALFWorld and WebShop actions

**Both environments put the original goal and recent actions into the hindsight target.** The last action could appear verbatim in the question asking the model to predict it. ALFWorld had a second way to expose the goal through the initial observation.

This branch fixes both paths for standard ALFWorld RELACE. The default WebShop template is unchanged. Two [opt-in WebShop templates](#clean-webshop-outcomes-opt-in) use a clean final state instead. The examples below explain the inputs to scoring. They do not measure the effect on training results.

## A WebShop checkout, step by step

In a simulated checkout, the goal was *I need a blue mug*. The agent took three actions.

| Step | Executed action |
| --- | --- |
| 1 | `search[mug]` |
| 2 | `click[item1]` |
| 3 | `click[buy now]` |

Imagine scoring step 2. The model has the search results and must choose an item. The hindsight prompt should tell it what outcome to reach. In a replay with the WebShop environment manager and two steps of history, the target included these lines, shortened for readability.

```text
[Target Page]
Your task is to: i need a blue mug.
[Observation 2: 'mug list', Action 2: 'click[item1]']
[Observation 3: 'item1 blue mug', Action 3: 'click[buy now]']
Your current observation is: Thank you for shopping with us! ...
```

The target gives away **the answer at step 2** and **the next action at step 3**. The task line also restores the original goal. I reproduced this with the multiple-choice prompt for the item click and the full-response fallback prompt for the search.

## Where the information enters the formula

Let $x_t$ be the context available before the action, including prior history and the current observation. Let $g$ be the original goal and $z$ the final observation. The action menu stays fixed when using multiple-choice scoring.

At temperature 1, standard RELACE compares scores for the same executed action under two goals.

$$
r_t = \frac{S_\theta(a_t \mid x_t, z)}{S_\theta(a_t \mid x_t, g)}
$$

For a multiple-choice probe, $S_\theta$ is the probability of the chosen label among the available choices. For fallback scoring, it is the geometric mean of token probabilities for the sampled response.

### 1. A full terminal prompt was used as the goal

Both environment managers return two fields. `anchor` holds the environment observation. `text` wraps it in a prompt for the next decision. The [rollout collector](../agent_system/multi_turn_rollout/rollout_loop.py) originally saved `text` in `final_obs` and copied it to every active step of the trajectory.

With two steps of history, the target can therefore look like

$$
\tilde z = \operatorname{Prompt}(g, o_{T-1}, a_{T-1}, o_T, a_T, z, \mathcal A_{T+1}).
$$

The numerator becomes $S_\theta(a_t \mid x_t, \tilde z)$. At $t=T$, the target can contain the very action $a_T$ being scored. If WebShop drops history for a long prompt, its task line still remains.

**ALFWorld fix.** With `adv_estimator=relace` and `hindsight_template=alfworld`, the collector uses the final game feedback from `anchor` for both wins and timeouts. The action prompt used during rollout stays unchanged.

### 2. The original goal survived in the initial observation

ALFWorld can return an initial observation like this.

```text
Hall.
Your task is to: find mug
```

At a later step, the task appears in the main instruction and again inside the remembered observation. The fallback formatter replaced only the first occurrence. Even with a clean final observation, the second copy could change the numerator from $S_\theta(a_t \mid x_t,z)$ to $S_\theta(a_t \mid x_t,g,z)$.

**ALFWorld fix.** The [full-response formatter](../verl/trainer/ppo/ray_trainer.py) removes the repeated task line after relabeling when `probe_task` is available. The [multiple-choice formatter](../relace/action_probes.py) already removed that line from the current observation and history. WebShop normally strips the instruction before storing page history in [`format_obs`](../agent_system/environments/env_manager.py).

## How much could the scores change?

With the default clipping bounds, RELACE normalizes the ratio over the trajectory and computes step credit before smoothing.

$$
\bar r = \frac{1}{T}\sum_{k=1}^{T} r_k,
\qquad
\rho_t = \operatorname{clip}\left(\frac{r_t}{\bar r+\epsilon},0.8,1.2\right),
\qquad
Q_t^H = \rho_t \gamma^{T-t} R(\tau).
$$

For example, if one ratio doubles, the trajectory mean changes too. Ignoring the tiny $\epsilon$ gives the following illustrative values.

| Ratios across three steps | Mean | Normalized and clipped weights |
| --- | --- | --- |
| 1, 1, 1 | 1 | 1, 1, 1 |
| 1, 2, 1 | 4/3 | 0.8, 1.2, 0.8 |

One changed prompt can affect credit at every step. The direction and size of any effect on past runs are unknown. The [credit calculation](../relace/core_relace.py) itself is unchanged.

## Clean WebShop outcomes (opt-in)

Two templates replace the terminal prompt with a short description of where the trajectory ended. They share that description word for word and differ in what happens to the goal.

| `RELACE_HINDSIGHT_TEMPLATE` | Numerator | Goal field of the hindsight prompt |
| --- | --- | --- |
| `webshop_state_only` | $S_\theta(a_t \mid x_t, z)$ | Replaced by the outcome, using the wording of `webshop` |
| `webshop_goal_plus_state` | $S_\theta(a_t \mid x_t, g, z)$ | Kept, followed by a separate `Observed final state` section |

A purchase and a timeout read as follows.

```text
The purchased product was: Stoneware Coffee Mug, 12 oz Ceramic Cup with Handle.
Selected color: blue.
Selected size: 12 ounce.
Displayed price: $15.99.
```

```text
No purchase was completed.
The final page was the product page for: Stoneware Coffee Mug, 12 oz Ceramic Cup with Handle.
Selected color: white.
Displayed price: $15.99.
```

**Where it comes from.** [`WebAgentTextEnv.step`](../agent_system/environments/env_package/webshop/webshop/web_agent_site/envs/web_agent_text_env.py) copies the named fields into `info["outcome"]` before a purchase resets the session. [`describe_outcome`](../relace/webshop_outcome.py) turns that record into text. The collector keeps the text from each trajectory's own last active step.

**What stays out.** The record never reads the goal, the reward, the search keywords or the click counts. Three less obvious sources are also handled.

- The simulator samples a hidden price for products listed with a range. The record uses the price shown on the page.
- The session stores options in the order they were clicked. The record uses the order on the page.
- Some titles contain an ASIN, which spells out a `click[ASIN]` action. ASINs are removed.

**Prompt length.** If the outcome does not fit in `data.max_prompt_length`, full-response scoring uses the original prompt for that step. Its ratio is then 1, and the trainer prints a warning. Nothing is truncated to make room.

The outcome still names the purchased product, and the current page may show that title next to its ASIN. That is the hindsight signal itself, not a copied action. With the goal and outcome side by side, the model can also judge whether they match.

## What remains open for the default WebShop template

The saved WebShop runs inspected used `hindsight_template=webshop` and `history_length=2`. Their recorded revisions used the full terminal prompt. This affects both `relace` and `relace_old`. It concerns training-time hindsight scoring. The original action was generated before the terminal outcome existed.

WebShop's [checkout page](../agent_system/environments/env_package/webshop/webshop/web_agent_site/templates/done_page.html) also includes a numeric score. Using `anchor` would remove the prompt wrapper but could still supply that score. The templates above use only the purchased item, its selected options and its displayed price. How they change training results has not been measured.

For ALFWorld, the legacy `relace_old` estimator still uses the full terminal prompt. It shares the duplicate-task cleanup when task metadata is available.

The [ALFWorld regression tests](../tests/test_action_probes.py) cover early wins, timeouts, and removal of the repeated reset instruction while preserving the original rollout prompt and action history. The [WebShop outcome tests](../tests/test_webshop_outcome.py) run the simulator itself, with sentinel values in the data that must not reach scoring.
