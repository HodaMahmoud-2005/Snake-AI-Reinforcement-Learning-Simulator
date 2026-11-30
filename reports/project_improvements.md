# Snake AI Reinforcement Learning Simulator — Project Improvements Audit

## Executive Summary

المشروع كان فيه بالفعل تلات algorithms من scratch، training defaults بـ 10,000 episode، model persistence بـ JSON، greedy evaluation وPygame playback. اللي كان ناقص هو workflow واحد يربط كل ده بتجارب معزولة وقابلة للتكرار، وmetrics تفصل بين أداء الـ policy، تكلفة التعلم، وسلوك العينة أثناء التدريب.

الـ graph القديم عرض حلقتين لأن كل training CSV مدخله حلقتين عند seed 42. Q-Learning سجّل `−20, −20` وREINFORCE سجّل `−22, −20`، وكلها صفر apples وصفر wins. الـ plotter رسم المدخلات فعليًا، و[توثيق الرسم](issue-18-learning-curves.md) وصف البيانات كـ sample. Git بيربط الـ CSV بالـ commit `cdf1816`، لكن أمر توليد الحلقتين مش موجود في الأدلة المحلية، فمصدرهم الدقيق مش مؤكد. الاختبارات المعنية بتوليد الـ CSVs والـ plots بتستخدم temporary directories.

Codex أضاف experiment CLI، instrumentation للـ learners، stochastic evaluation لـ REINFORCE، وvalidation أقوى للـ model files. أصلح تكرار وقت التخطيط على صفوف كل sweep، وشال فلترة kwargs الصامتة والـ coercion بتاع coordinates. الـ environment، رياضيات الـ algorithms التلاتة، وأصول الـ Pygame فضلوا زي ما كانوا. مقارنة 60,000 training row من `original/` و`baseline/` أكدت التطابق في reward وsteps وapples وsuccess وterminated وtruncated. الـ selected parameters هي نفسها الـ defaults، والـ paired benchmark أكد تطابق الأداء. التحسن المثبت في طريقة القياس والتشغيل والـ reliability.

المشروع جاهز للعرض على البورد الحالي. آخر اختبار فعلي في المراجعة دي **247 passed، صفر failures/errors، وتحذير dependency واحد**. لو التسليم محتاج تشغيل الـ GUI فورًا على جهاز تاني، لازم نسخة التسليم تشمل الـ saved model artifacts المستخدمة معاه، لأنها local وGit-ignored.

## Contents

1. [Audit scope and files](#audit-scope-and-files)
2. [Value Iteration](#value-iteration)
3. [Q-Learning](#q-learning)
4. [REINFORCE](#reinforce)
5. [Training pipeline](#training-pipeline)
6. [Experiment runner](#experiment-runner)
7. [Model persistence and playback](#model-persistence-and-playback)
8. [Evaluation](#evaluation)
9. [Visualization](#visualization)
10. [Tuning results](#tuning-results)
11. [Performance tables](#performance-tables)
12. [Experiment directories](#experiment-directories)
13. [Tests](#tests)
14. [Team ownership](#team-ownership)
15. [Project structure](#project-structure)
16. [Reproduction](#reproduction)
17. [Conclusions and readiness](#conclusions-and-readiness)
18. [Academic discussion](#academic-discussion)

## Audit scope and files

الـ before هو Git `HEAD ee78b66` على `main` المتتبع لـ `origin/main`. الـ after هو الـ working tree المحلي وقت الفحص. أثناء المراجعة حالة بعض ملفات `results/` اتغيّرت خارج تعديل التوثيق. آخر Git status أظهر 7 legacy CSVs و2 legacy PNGs كـ tracked deletions، والـ ZIPs اللي ظهرت في أول فحص اختفت. راجعت الأدلة التاريخية من `HEAD`. قريت `git status` و`git diff HEAD` وملفات الـ runner والاختبارات الجديدة مباشرة. الـ commits بتأكد إن `4a60c15` أضاف Q-Learning، `cdf1816` أضاف training orchestration، `49f51fb` أضاف JSON persistence، `7649332` أضاف evaluation، و`e2258bf` و`3dbe76d` أضافوا الرسم وsafe PNG replacement. الـ Pygame playback موجود من `caf179a` والـ branding من `6666c5b`. المقارنة الكودية ممكنة من Git. أمر التشغيل الأصلي للـ two-point plot وهوية منفّذ الـ reruns الإضافية مش محفوظين في الأدلة اللي اتفحصت.

الاسم في الجدول صاحب مسؤولية المراجعة حسب تقسيم الفريق. التعديلات اللي اتعملت في جولة التحسين السابقة نفّذها Codex. تغييرات الـ working tree اللي مصدرها مش مثبت موضّحة لوحدها.

| File | Status | Team member | Original behavior | Modification and reason | Actual impact |
|---|---|---|---|---|---|
| [agents/value_iteration.py](../agents/value_iteration.py) | Reviewed, unchanged | Hoda | BFS، cache، Bellman، policy extraction | الـ regression مطابق | نفس الحل |
| [agents/q_learning.py](../agents/q_learning.py) | Modified | Basmala | Tabular update وepsilon logs | TD error وdiscounted return | تشخيص أدق بنفس الـ updates |
| [agents/reinforce.py](../agents/reinforce.py) | Modified | Jowairya | Softmax وgradient norm موجودين | Entropy وdiscounted return | قياس ثقة الـ policy |
| [configs/settings.py](../configs/settings.py) | Modified | Hany | GameConfig وRewardConfig وRLConfig | أضاف ExperimentConfig | defaults موحدة للـ runner |
| [training/train.py](../training/train.py) | Modified | Basmala | trainer مشترك بـ fixed defaults وbasic CSV | explicit config وtyped metrics وprogress وDP timings | بيانات قابلة للمقارنة وتشخيص أحسن |
| [training/model_io.py](../training/model_io.py) | Modified | Basmala | JSON schema v1 وحفظ مباشر | strict coordinates وقراءة أقوى وtransactional file replacement | رفض ملفات تالفة أكتر وحماية الملف السابق أثناء الكتابة |
| [training/experiments.py](../training/experiments.py) | New | Basmala | APIs وentry points متفرقة | orchestration بخمس modes | نتائج وmodel paths معزولة |
| [evaluation/evaluate.py](../evaluation/evaluate.py) | Modified | Jowairya | fixed greedy evaluation | stochastic selector وmetrics إضافية | مقارنة greedy وstochastic من نفس التدريب |
| [visualization/plots.py](../visualization/plots.py) | Modified | Mohamed | صورتين من legacy CSVs | صور متعددة من experiment CSVs وseed bands | تشخيص منحنيات كل run |
| [visualization/renderer.py](../visualization/renderer.py) | Modified | Mohamed | flat model directory | experiment directory وseed | GUI يقرأ نفس artifacts |
| [environment/game.py](../environment/game.py), [environment/snake_env.py](../environment/snake_env.py) | Reviewed, unchanged | Hany | deterministic transitions وlive environment | قواعد البورد ثابتة | مقارنة بنفس البيئة |
| [main.py](../main.py) | Modified | Basmala / Mohamed | empty file | delegates للـ renderer | أمر launch من الجذر |
| [utils/helpers.py](../utils/helpers.py), [requirements.txt](../requirements.txt) | Unchanged | Shared | utilities وdependencies | مفيش diff | نفس dependencies |
| [visualization/environment_diagrams.py](../visualization/environment_diagrams.py)، `assets/` وenvironment PNGs | Unchanged | Mohamed / Hany | environment diagrams وbranding | الملفات موجودة | نفس environment assets |
| Legacy `results/metrics/*.csv` (7) و`results/figures/` training/convergence PNGs (2) | Working-tree deletions observed | Unverified | tracked historical artifacts | متاحين في HEAD | الأدلة التاريخية لسه قابلة للقراءة من Git |
| [.gitignore](../.gitignore) | Modified | Shared | `models/` already ignored | Codex أضاف `/results/experiments/`؛ الـ diff الحالي فيه كمان `.pytest_tmp_new/` وتنسيق من غير attribution مؤكد | generated runs local |
| [tests/test_model_io.py](../tests/test_model_io.py) | Modified | Basmala | round-trip وcompatibility وinvalid values | أربع coordinate rejection cases | يمنع regression في decoder |
| [tests/test_experiments.py](../tests/test_experiments.py) | New | Basmala / Shared | `test_integration.py` كان TODO | تلات workflow tests | smoke، tuning/benchmark، capped planner |
| باقي `tests/` | Reviewed, unchanged | Module owners | rules، planner، learners، evaluation، plots، UI | التغطية الأصلية مستمرة | regression checks |
| [docs/q_learning.md](q_learning.md), [docs/reinforce.md](reinforce.md), [docs/evaluation.md](evaluation.md) | Modified | Basmala / Jowairya | شرح المسارات الأصلية | metrics وevaluation protocol | تفسير سلوك التجارب |
| [docs/issue-18-learning-curves.md](issue-18-learning-curves.md), [docs/issue-21-pygame-interface.md](issue-21-pygame-interface.md) | Modified | Mohamed | legacy plots وflat CLI | seed-band plots وexperiment playback | أوامر وتصوير حاليين |
| [docs/experiment_pipeline.md](experiment_pipeline.md), [reports/algorithm_comparison.md](../reports/algorithm_comparison.md) | New | Shared | مفيش تقرير موحد للتجارب | workflow + measurements | evidence وتسليم |
| [docs/project_improvements.md](project_improvements.md) | New | Shared | مفيش audit تفصيلي موحد | الملف الحالي | مرجع للمناقشة |
| [docs/value_iteration.md](value_iteration.md), [docs/environment_rules.md](environment_rules.md), [docs/deterministic_transition.md](deterministic_transition.md), [docs/environment_diagrams.md](environment_diagrams.md), [reports/environment_report.md](../reports/environment_report.md) | Unchanged | Hoda / Hany / Mohamed | docs أصلية | فضلوا زي ما هم | مرجع للـ algorithm والبيئة |
| `agents/__init__.py`, `evaluation/__init__.py`, `training/__init__.py`, `visualization/__init__.py` | Pre-existing deletion | Shared | empty tracked files | كانوا محذوفين قبل جولة Codex | Python module commands اشتغلت من الجذر |
| `results/figures.zip` و`results/metrics.zip` | Untracked initially, absent in final check | Unverified | مفيش tracked copy | حالة خارج تعديل التوثيق | مش مصدر للأرقام |

## Value Iteration

**Owner** Hoda. **Locations** [enumerate_reachable_states L54](../agents/value_iteration.py#L54)، [build_transition_model L155](../agents/value_iteration.py#L155)، [value_iteration L281](../agents/value_iteration.py#L281)، [extract_optimal_policy L343](../agents/value_iteration.py#L343)، [plan_value_iteration L405](../agents/value_iteration.py#L405).

قبل وبعد، BFS بيبدأ من approved initial states وبيعدّي على nonterminal successors. الـ transition model بيخزّن ناتج كل `(state, action)`. الـ Bellman sweeps synchronous وبتوقف حسب tolerance أو iteration cap. الـ terminal edge بياخد immediate reward، والـ nonterminal edge بيضيف discounted continuation. بعد convergence بيتستخرج greedy policy بـ deterministic tie-breaking. الـ planner بيحل uncapped model، والـ environment أثناء التقييم بيطبق 60-step cap.

| Metric | Original reference | Current independent CLI |
|---|---:|---:|
| Reachable nonterminal states | 381 | 381 |
| Cached transitions | 1,143 | 1,143 |
| Terminal / nonterminal transitions | 385 / 758 | 385 / 758 |
| Bellman sweeps | 18 | 18 |
| Final delta | 0 | 0 |
| Policy coverage | 381/381 | 381/381 |
| Initial state value / action | 67.763947193 / STRAIGHT | 67.763947193 / STRAIGHT |
| Apples / successful steps | 3 / 13 | 3 / 13 |
| Undiscounted reward / discounted return | 120 / 67.763947193 | 120 / 67.763947193 |

الـ core planner اتساب لأن الـ regression والـ tests أكدوا نفس السلوك. الفرق في integration. الـ training wrapper بيمرر `gamma` وplanning limits مباشرة، وقت التخطيط بيتسجل مرة للـ run، والـ experiment runner بيرفض يكمل لو `policy is None`. الـ old evaluator كان بالفعل بيرفض nonconverged runs قبل الحفظ؛ المسار الجديد ضاف نفس الحماية وفيه `converged` metadata وmodel I/O checks. مثال مقارنة للـ residual row:

```diff
- "elapsed_seconds": elapsed,
+ "elapsed_seconds": None,
```

الـ elapsed time الكلي بيغطي enumeration وtransition cache وBellman sweeps وpolicy extraction، ويتسجل في `training_summary.csv`. الـ tests بتغطي state count، model consistency، terminal handling، policy extraction والـ iteration cap. وقت الـ benchmark موضح في جدول الأداء كـ wall-clock، ومفيش speedup algorithmic مثبت. [المرجع الأصلي](value_iteration.md) · [الـ residuals](../results/experiments/baseline/runs/value_iteration/seed_42/metrics/value_iteration_residuals.csv) · [اختبارات الـ planner](../tests/test_value_iteration.py)

## Q-Learning

**Owner** Basmala. **Locations** [QLearningAgent L33](../agents/q_learning.py#L33)، [update L150](../agents/q_learning.py#L150)، [train_q_learning L210](../agents/q_learning.py#L210).

قبل وبعد، الـ Q-table بتستخدم `SnakeState` كامل، والقيم الجديدة صفر. `peek_values` للقراءة، و`values_for` لإنشاء entry وقت التحديث. الـ agent عنده RNG محلي بـ seed، بيختار epsilon-greedy، وبيعمل decay مرة بعد الحلقة مع minimum clamp. الـ tie-breaking وgreedy evaluation فضلوا deterministic. الـ terminal target هو reward، والـ nonterminal target هو `r + gamma * max Q(s_next, a)`. الـ truncation الخارجي بيعمل bootstrap زي الأول. الـ optimizer والحركة اللي اتعلمها الـ agent تحت نفس الإعدادات فضلوا زي ما هم.

```diff
- new_value = old_value + self.alpha * (target - old_value)
+ self.last_td_error = target - old_value
+ new_value = old_value + self.alpha * self.last_td_error
```

`train_q_learning` بياخد الـ TD error بعد كل update ويجمع absolute mean وmax، وبيجمع `discounted_return += discount * reward` مع `discount *= agent.gamma`. الـ log كان فيه أصلًا `epsilon` و`q_updates`، والـ shared trainer دلوقتي بيصدرهم مع `q_table_size`. الـ benefit هو تتبع الـ exploration وجودة الـ updates. الاختبارات الأصلية بتغطي target وtruncation والـ RNG والـ greedy purity، والـ smoke test بيتأكد إن alpha override وصلت للـ model وإن epsilon بيتناقص.

| Hyperparameter | Original | Selected | Changed? | Reason |
|---|---:|---:|---|---|
| Gamma | 0.95 | 0.95 | No | ثابت في البروتوكول |
| Alpha | 0.1 | 0.1 | No | ties على score |
| Epsilon start | 1.0 | 1.0 | No | ثابت في البحث |
| Epsilon decay | 0.9995 | 0.9995 | No | ties على score |
| Epsilon minimum | 0.05 | 0.05 | No | ties على score |

الـ baseline training win rate كان 52.78% على كل الحلقات و85.67% في آخر 100. التدريب بيشمل بداية الـ policy الضعيفة وrandom exploration حتى عند epsilon floor. الـ final greedy eval بيستخدم أفضل action معروف من غير epsilon، فوصل 100% من نقطة البداية نفسها. [اختبارات Q-Learning](../tests/test_q_learning.py) · [Training summary](../results/experiments/baseline/training_summary.csv)

## REINFORCE

**Owner** Jowairya. **Locations** [softmax L24](../agents/reinforce.py#L24)، [collect_episode L136](../agents/reinforce.py#L136)، [compute_episode_gradients L197](../agents/reinforce.py#L197)، [reinforce_update L226](../agents/reinforce.py#L226).

قبل وبعد، Softmax بتطرح أكبر logit للاستقرار العددي، والـ action sampling بياخد من التوزيع باستخدام RNG محلي. الـ trajectory بتتجمع مع policy ثابتة خلال الحلقة، و`discounted_returns` بتحسب reward-to-go. التحديث vanilla بيجمع `gamma**t * G_t * grad(log pi(a_t | s_t))` ويعمل ascent على logits بعد الحلقة. الـ truncation بيستخدم finite sampled return. الـ gradient norm كان موجود بالفعل داخل `EpisodeLog` واتضاف للـ experiment CSV. التغيير جوه الـ agent هو تسجيل discounted return وentropy قبل تعديل logits.

```python
# Before
returns = discounted_returns(trajectory.rewards, gamma)
grads = compute_episode_gradients(policy, trajectory, returns, gamma)
# After, additionally before the update
entropy = {
    state: -sum(p * log(p) for p in policy.probabilities(state) if p > 0)
    for state in grads
}
```

الـ log بياخد متوسط entropy بالنات لكل visit خلال الحلقة و`returns[0]` كبداية الـ discounted return. `states_updated` موجود قبل كده، والـ trainer بيضيف `learned_states`. انخفاض entropy معناه اختيار أكثر تركيزًا، والـ reward هو الدليل المنفصل على جودة المسار. الاختبارات الأصلية بتغطي stable Softmax وgradient direction وتراكم التحديثات والـ truncation. اختبار الـ runner بيتحقق من `reinforce_alpha` المحفوظ والـ stochastic selector من غير تعديل logits.

| Hyperparameter | Original | Selected | Changed? | Reason |
|---|---:|---:|---|---|
| Gamma | 0.95 | 0.95 | No | ثابت في البروتوكول |
| Learning rate | 0.01 | 0.01 | No | أعلى stochastic win rate |
| Initial logit | 0.0 | 0.0 | No | ثابت في البحث |

Variance-reduction baseline وgradient clipping كانوا أفكار اختيارية، والـ code الحالي vanilla. الـ stochastic والـ greedy evaluation اتضاف لهم فصل في الـ runner. اختلاف sampled trajectories بدري ممكن يقوّي actions مختلفة ويغير إمتى الـ policy توصل لأول win. ده تفسير mechanism، والـ evidence المقاس هو فرق seed 48 و49، أول win في episode 838 و8,174 على الترتيب. الاختبار ما بيعزلش action أو trajectory بعينها كسبب. [اختبارات REINFORCE](../tests/test_reinforce.py) · [Benchmark training](../results/experiments/benchmark/tuned/training_summary.csv)

## Training pipeline

**Owner** Basmala، وHany للـ shared config. **Locations** [EpisodeMetrics L31](../training/train.py#L31)، [TrainingResult L62](../training/train.py#L62)، [run_training L92](../training/train.py#L92)، [ExperimentConfig](../configs/settings.py#L111).

| Improvement | Before | Current behavior | Impact and verification |
|---|---|---|---|
| Episode budgets and hyperparameters | `episodes` موجود وdefault 10,000، agent defaults implicit | accepts `rl_config`، passes alpha/gamma/epsilon explicitly، validates positive integer budget | override لـ run واحد من غير تعديل defaults؛ smoke round-trip |
| Stable agent lifetime | agent والـ env created once per run | نفس الطريقة، reset لكل episode، cyclic `start_index`؛ log count لازم يساوي واحد | metrics وseed reproducibility؛ original/baseline 60,000 match |
| Seed orchestration | `run_training` يقبل seed واحد والـ old evaluator بيعمل sequence | `experiments._run` يكرر method/seed pairs من list صريحة وعند كل seed agent جديد | arbitrary seeds وعزل run outputs؛ smoke باثنين seeds |
| Progress and timing | إجمالي elapsed ووقت الحلقة | `progress_every` 0 للسكوت، وإلا cadence ونهاية run؛ `perf_counter` لكل حلقة وكلي وتراكمي | تعرف budget اللي اتنفذ وتفصل logging/measurement عن تعلم policy |
| Episode schema | reward وsteps وapples وflags وtime | نفس الحقول مع `discounted_return` و`termination_reason` و`cumulative_seconds` و`cumulative_interactions`، وحقول Q/R الخاصة | diagnostics في CSV؛ smoke بيجمع steps ويقارن cumulative |
| Diagnostics | raw agent logs وفيها حقول مش exported | `epsilon` و`q_updates` وQ-table size وTD errors، أو gradient norm وentropy وstates updated/learned | رسوم inspection حسب algorithm |
| Planner options | `_accepted_kwargs` كانت بتفلتر حسب signature | passes non-None options للـ planner مباشرة، ويرفض planning-only arguments مع learning algorithms | يقلل silent misconfiguration؛ cap tests |
| Planning metrics | نفس total runtime في كل residual row | residual لكل sweep، elapsed row فاضي، total once، صفر learning episodes | timing صحيح؛ capped-plan test |
| Output directories | `output_dir` موجود وlegacy defaults بتكتب في `results/metrics` | runner يحدد directories جديدة لكل experiment وvariant وmethod وseed | رفض existing experiment root؛ direct APIs لسه ممكن تستبدل CSV داخل output dir مقصود |

```python
# Before
agent = QLearningAgent(seed=seed)
log = logs[-1]

# After (excerpt)
policy = QLearningAgent(
    seed=seed, alpha=rl_config.q_learning_alpha, gamma=rl_config.gamma,
    epsilon=rl_config.epsilon_start, epsilon_decay=rl_config.epsilon_decay,
    epsilon_min=rl_config.epsilon_min,
)
if len(logs) != 1:
    raise RuntimeError("Trainer must return one log per completed episode")
log = logs[0]
interactions += log.steps
```

`EpisodeMetrics.episode_return` حافظ على اسم legacy وبيمثل **undiscounted total reward**. العمود الجديد `discounted_return` بيسجل `sum(gamma**t * r_t)`. `_write_method_summary` بيستبدل row لنفس method جوه مجلد الـ run. الـ experiment root الجديد هو اللي بيحمي التجربة السابقة. مفيش resume أو rollback شامل لو run وقف بعد إنشاء المجلد. اختيار hyperparameters مختلفة ممكن يغير learning، والـ instrumentation والعزل لوحدهم وظيفتهم measurement وmanagement. [Trainer tests](../tests/test_train.py) · [Experiment tests](../tests/test_experiments.py)

## Experiment runner

**Owner** Basmala للمراجعة، implementation من Codex. **File** [training/experiments.py](../training/experiments.py). قبل الإضافة، كان فيه `run_training` وlegacy evaluator وplotter كمسارات مستقلة. الـ user كان محتاج يجمع seeds والتكوين والحفظ والتقييم يدويًا. الـ module بيدير المسارات وبيستدعي الـ APIs الأصلية من غير إعادة تنفيذ updates فيها.

```python
# Before, a caller ran one method and one seed directly
result = run_training("q_learning", episodes=10_000, seed=42, output_dir=metrics_dir)

# After, runner excerpt for each method and seed
for index, seed in enumerate(args.seeds, 1):
    folder = root / "runs" / method / f"seed_{seed}"
    result = run_training(
        method, episodes=args.episodes, seed=seed, rl_config=rl,
        progress_every=args.progress_every,
        max_iterations=args.max_iterations if method == "value_iteration" else None,
        output_dir=folder / "metrics",
    )
```

| Function | Location | Responsibility |
|---|---:|---|
| `_json`, `_table`, `_export` | 33–44 | JSON manifest وCSV read/export |
| `_model` | 47 | اختار saver الصحيح، خزّن metadata، واعمل reload عشان اللي يتقيّم هو نفس artifact |
| `_run` | 69 | train/plan، first-win metrics، evaluate fixed selectors، summaries وMarkdown |
| `_tune` | 140 | staged candidate sweep، cache للتكوينات المتكررة، selection وreport |
| `_compare` | 185 | join بـ `(method, policy_mode)` وbaseline/selected deltas |
| `_options` | 214 | mode-specific defaults وargument validation |
| `_load_overrides` | 254 | JSON overrides وreject unknown fields والتداخل بين tuning وbenchmark seeds المسجلة |
| `main` | 280 | argparse، safe root creation، manifest، dispatch وplot regeneration |

الأعلام المشتركة للتجارب التدريبية هي `--algorithms` و`--episodes` و`--evaluation-episodes` و`--seeds` و`--output-dir` و`--progress-every` و`--moving-average` و`--save-models` و`--generate-plots`. smoke يقبل `--config` لو هتختبر overrides، benchmark يحتاجه ويقبل `--baseline-dir` التاريخي. `--mode plots` يقبل `--output-dir` و`--moving-average`. الـ config schema فيه `algorithms`، `tuning_seeds`، و`max_iterations` عند استخدام Value Iteration. selection config المتولد بيسجل tuning seeds عشان التداخل يترفض.

| Mode | Training? | Flow and modules | Output and when to use |
|---|---|---|---|
| `smoke` | Yes، صغير | `run_training` وplanner ثم save/reload ثم eval ثم plots | default 10 train/5 eval وseed 42. manifest، summaries، per-seed metrics، models وصور smoke. استخدمه لاختبار الربط |
| `baseline` | Yes | نفس المسار بالـ defaults؛ 10,000/100 و42–44 | reference config، model/metrics لكل seed، summaries وصور. الحفظ والرسم تلقائيين هنا وفي smoke |
| `tune` | Yes، لكل candidate | `_tune` حول `_run` للـ learners؛ 45–47 | `candidates/` و`evaluation_summary.csv` للـ stages و`selected_config.json`. الحفظ والرسم optional بالأعلام |
| `benchmark` | Yes، مرتين | `_run` للـ defaults ثم overrides على نفس seeds 48–50؛ `_compare` | variant subdirs و`comparison_summary.csv`. `--baseline-dir` ينسخ historical summary للاسترشاد، والـ paired baseline بيتدرب من جديد |
| `plots` | No | `generate_experiment_plots` من existing CSVs | refresh PNGs تحت `figures/` بدون تغيير metrics أو models |

```mermaid
flowchart TD
    C["Experiment CLI and manifest"] --> M{"Mode"}
    M -->|plots| P["Read existing CSVs and write figures"]
    M -->|smoke or baseline| S["Choose methods, budget, seeds"]
    M -->|tune| T["Build staged candidates"]
    M -->|benchmark| B["Pair default and selected settings"]
    S --> R["Run each method and seed"]
    T --> R
    B --> R
    R --> A{"Algorithm"}
    A -->|Value Iteration| VI["Plan from deterministic transitions"]
    A -->|Q-Learning or REINFORCE| RL["Train with live SnakeEnv transitions"]
    VI --> G{"Policy available?"}
    RL --> G
    G -->|No| X["Stop and preserve available metrics"]
    G -->|Yes| J{"Save models?"}
    J -->|Yes| IO["Write and reload JSON"]
    J -->|No| E["Evaluate fixed policy"]
    IO --> E
    E --> O["Export per-run metrics and summaries"]
    O --> Q["Select candidate or compare variants when applicable"]
    Q --> F{"Generate plots?"}
    F -->|Yes| P
    F -->|No| D["Finish with saved artifacts"]
    IO --> UI["Optional Pygame playback"]
```

التحقق موجود في smoke على seedين، tuning/paired benchmark صغير داخل pytest، والـ full artifacts الفعلية. [دليل pipeline](experiment_pipeline.md) · [Experiment tests](../tests/test_experiments.py)

## Model persistence and playback

**Owners** Basmala للـ persistence وMohamed للـ UI. **Locations** [`_decode_state` L42](../training/model_io.py#L42)، [`_write` L82](../training/model_io.py#L82)، [`_read` L111](../training/model_io.py#L111)، [`load_model` L347](../training/model_io.py#L347)، [`DemoSession.start` L81](../visualization/renderer.py#L81)، [renderer CLI L316](../visualization/renderer.py#L316).

الـ versioned schema **v1** والـ complete state serialization موجودين من قبل. `SnakeState` فيه ordered head-to-tail body وfood أو `null`. Q-Learning يخزّن `values`، وREINFORCE `logits` بترتيب LEFT/STRAIGHT/RIGHT، وValue Iteration يخزن `action` باسم enum. `configuration` بتمثل compatibility مع game/rewards/RL config المتوقع، و`parameters` و`metadata.rl_config` في experiment models بيسجلوا effective parameters. مثلًا `parameters.epsilon` هي قيمة آخر التدريب، و`metadata.rl_config.epsilon_start` هي البداية.

```diff
- body = tuple(tuple(int(coord) for coord in point) for point in data["body"])
+ body = tuple(point(value) for value in data["body"])
```

`point` بتشترط JSON list بطول 2 وقيم integer حقيقية داخل grid، وبتستبعد bool والـ fractional input. `_decode_state` كمان بيرفض empty/duplicate body positions، وبيستخدم في save وload. ده validation هندسي للـ shape والـ bounds، وفيه game reachability checks أوسع ممكن تتضاف مستقبلًا. `_read` بيرفض schema/algorithm/config mismatch وinvalid seed أو metadata أو non-finite values. الـ duplicate state entries وinvalid action vectors كانت مرفوضة بالفعل، والـ Value Iteration loader بقى يراجع gamma/tolerance وconvergence metadata لو موجودة. الـ saver بيرفض `converged=False` صراحة. الـ v1 القديم يقدر يعدي من غير `artifact_type` بشرط باقي schema يبقى صالح.

```diff
- destination.write_text(content, encoding="utf-8")
+ with temporary_file:
+     temporary_file.write(content)
+ temporary_path.replace(destination)
```

الـ same-directory temp file بيتقفل قبل replace على Windows. ده يحافظ على الملف القديم لو الكتابة نفسها فشلت قبل الـ replace. الـ test addition بيثبت coordinate checks، والـ existing round-trips بتثبت استرجاع القيم والـ policy. مفيش test مخصوص لفشل model replacement؛ فيه test أصلي منفصل لنفس failure pattern في PNG export.

ده **مقتطف مختصر** من model فعلي لـ benchmark seed 48. كائنات configuration وmetadata مختصرة للتوضيح، والملف الكامل مربوط تحت.

```json
{
  "schema_version": 1,
  "algorithm": "q_learning",
  "artifact_type": "inference",
  "seed": 48,
  "configuration": {
    "game": {"grid_width": 5, "grid_height": 5},
    "rewards": {"food": 10.0, "win_bonus": 100.0, "move": -1.0, "collision": -20.0},
    "reinforcement_learning": {"gamma": 0.95}
  },
  "parameters": {"alpha": 0.1, "epsilon": 0.05, "epsilon_decay": 0.9995, "epsilon_min": 0.05, "gamma": 0.95},
  "metadata": {"training_seed": 48, "training_episodes": 10000, "evaluation_episodes": 100},
  "entries": [
    {"state": {"body": [[1, 2], [0, 2]], "food": [3, 0]}, "values": [-19.999999999999986, 67.76394719301715, 59.20690306525917]}
  ]
}
```

الـ artifact مناسب للـ inference وبيحفظ state tables، لكن مفيهوش RNG state أو episode position كفاية لاستكمال التدريب بالظبط. موجود أيضًا فرق بين reported configuration default وeffective override في `parameters`/metadata، عشان الـ approved game config يفضل compatible.

```diff
- path = self.model_dir / f"{self.algorithm}.json"
+ directory = self.model_dir
+ if self.experiment_seed is not None:
+     directory = directory / "runs" / self.algorithm / f"seed_{self.experiment_seed}" / "models"
+ path = directory / f"{self.algorithm}.json"
```

`main.py` كان فاضي وبقى يستدعي renderer CLI. `--model-dir` لسه flat، و`--experiment-dir` لازم مع `--seed`. الـ UI بيعمل greedy action أو planner lookup، والـ benchmark بيعمل reload لو الحفظ مفعّل، والـ legacy evaluator بيحفظ ويعيد التحميل في temp dir زي الأول. `DemoView` والـ controls والـ art ثابتين. [Actual model](../results/experiments/benchmark/tuned/runs/q_learning/seed_48/models/q_learning.json) · [Model tests](../tests/test_model_io.py) · [UI tests](../tests/test_game_ui.py)

## Evaluation

**Owner** Jowairya. **Locations** [EpisodeRecord L87](../evaluation/evaluate.py#L87)، [make_stochastic_selector L148](../evaluation/evaluate.py#L148)، [evaluate_policy L162](../evaluation/evaluate.py#L162)، [summarize_run L232](../evaluation/evaluate.py#L232)، [summarize_method L273](../evaluation/evaluate.py#L273).

قبل التغيير، legacy evaluator كان بالفعل بيدرّب ويحفظ ويعمل reload ثم fixed greedy eval ويحسب reward وwins وapples وwinning steps وtraining time وacross-seed SD. بعد التغيير لسه greedy، والـ runner بيوفر policy mode منفصل لـ REINFORCE stochastic. Q-Learning eval بيستدعي `greedy_action` من غير epsilon أو تحديث Q-table. Value Iteration بيعمل policy lookup، وREINFORCE stochastic بيستخدم read-only probabilities مع RNG جديد seeded من run seed، مستقل في الحالة عن RNG التدريب. الـ environment بياخد نفس run seed وبنفس approved cyclic starts في كل الطرق. مفيش training updates أثناء evaluation.

```diff
- state, _, _, _, info = env.step(selector(state))
+ state, reward, _, _, info = env.step(selector(state))
+ discounted_return += discount * reward
+ discount *= gamma
```

| Metric | Meaning and aggregation |
|---|---|
| Mean total reward | متوسط مجموع rewards من غير discount |
| Mean discounted return | متوسط `sum(gamma**t * r_t)`، و`t=0` في أول خطوة |
| Win / collision / truncation rate | success fraction، terminal non-win fraction في الـ game الحالي، step-cap fraction |
| Mean apples / mean steps | المتوسط لكل episodes؛ winning steps بيتحسب على wins فقط، و`N/A` لو مفيش |
| Reward SD / bounds | sample SD وmin/max للـ episode rewards داخل run؛ summary بتحسب mean/SD لِـ run aggregates عبر seeds |
| Training and planning time | wall-clock لعملية learning أو planning؛ different computational work |
| Evaluation time and interactions | مجموع `elapsed_seconds` وsteps لكل evaluated seed/mode؛ عبر seeds ظاهر mean وsample SD |

المقارنة عادلة في البورد والـ reward schedule والـ start budget وبذور كل variant. التخطيط عنده model كامل والـ training budget خاص بالـ learners. من start واحد deterministic، 100 greedy episode بتكرر نفس trajectory لنفس policy، فـ 100 wins تأكيد لسلوكها في الحالة دي، ومش دليل generalization. الـ stochastic runs ممكن تختلف داخل نفس seed بسبب action sampling. الـ exact wall-clock بطبيعته بيتغير. اختبارات evaluation بتغطي schedule وgreedy purity والتكرار والـ aggregates؛ experiment test بيختبر stochastic purity وpolicy modes. [Legacy and current evaluation docs](evaluation.md) · [Evaluation tests](../tests/test_evaluate.py)

## Visualization

**Owner** Mohamed. **Locations** [legacy plot entry L158](../visualization/plots.py#L158)، [`_experiment_curve` L176](../visualization/plots.py#L176)، [`_experiment_curves` L188](../visualization/plots.py#L188)، [`_experiment_bars` L217](../visualization/plots.py#L217)، [`generate_experiment_plots` L238](../visualization/plots.py#L238).

الـ legacy plotter كان بيقرأ training CSV واحد لكل learner ويرسم trailing means، وبيطلع رسم مستقل للـ planner. نفس entry point موجود، والـ experiment path بيقرأ per-seed CSVs وبيشترط تطابق episode indices. لكل seed بيحسب mean لآخر `min(t, window)` نقطة حتى episode `t`، فالـ curve aligned مع الحلقة الحالية. default window = 100 و`--moving-average 1` يزيل smoothing. بعدها mean عبر seeds عند نفس الحلقة، والـ band هو ±1 sample SD للـ smoothed values مع أكتر من seed. ده وصف للتشتت ومعاه احتمال تجاوز النطاق النظري للـ metric في أجزاء من الشريط.

```python
# Before, one series from a legacy method CSV
axis.plot(episodes, _trailing_mean(values, window), label=method)
# After, per-seed trailing means summarized point by point
axis.plot(episodes, mean, color=color, linestyle=style, label=method)
if len(paths) > 1:
    axis.fill_between(episodes, mean - std, mean + std, color=color, alpha=0.16)
```

| Graph | Input and calculation | X / Y | Actual reading and change |
|---|---|---|---|
| [training_learning_curves.png](../results/experiments/baseline/figures/training_learning_curves.png) | learner episode CSVs؛ trailing mean لـ `episode_return` و`success × 100` و`apples` | Episode / reward، win %، mean apples | كان موجود legacy؛ الحالي عبر seeds. الـ first-100→last-100 reward هو −21.76→100.86 للـ Q و−22.61→120 للـ R؛ last-window wins 85.67% و100% |
| [discounted_return_curves.png](../results/experiments/baseline/figures/discounted_return_curves.png) | `discounted_return` لكل learner، smoothed | Episode / discounted reward | جديد؛  first→last 100، Q −19.44→55.73، R −19.59→67.76 |
| [episode_length_curves.png](../results/experiments/baseline/figures/episode_length_curves.png) | `steps` لكل learner، smoothed | Episode / steps | جديد؛ Q 3.46→12.74، R 4.12→13.00؛ الحلقات المبكرة غالبًا أقصر والأخيرة أقرب للـ win path |
| [q_learning_epsilon_decay.png](../results/experiments/baseline/figures/q_learning_epsilon_decay.png) | Q CSV `epsilon` المستخدم، smoothed | Episode / exploration probability | جديد؛ متوسط أول 100 حوالي 0.97565 وآخر 100 عند 0.05 |
| [q_learning_td_error.png](../results/experiments/baseline/figures/q_learning_td_error.png) | `mean_abs_td_error`، smoothed | Episode / mean absolute TD error | جديد؛ أول→آخر 100، 4.909→0.078 تقريبًا |
| [reinforce_gradient_norm.png](../results/experiments/baseline/figures/reinforce_gradient_norm.png) | `gradient_norm`، smoothed | Episode / L2 norm | جديد؛ 26.975→0.031 في أول وآخر 100 |
| [reinforce_policy_entropy.png](../results/experiments/baseline/figures/reinforce_policy_entropy.png) | `policy_entropy`، smoothed | Episode / entropy nats | جديد؛ 1.012→0.001 في أول وآخر 100 |
| [value_iteration_convergence.png](../results/experiments/baseline/figures/value_iteration_convergence.png) | `value_iteration_residuals.csv`، raw residual لأول saved seed | Bellman sweep / max absolute value change | أصل الرسم موجود؛ filepath بقى جوه التجربة. residual من 110 للصفر عند sweep 18 |
| [evaluation_comparison.png](../results/experiments/baseline/figures/evaluation_comparison.png) | `evaluation_summary.csv`، reward mean مع seed SD error bars | Method/mode / reward | جديد؛ الـ greedy bars عند 120 والـ stochastic عند 119.58 |
| [training_time_comparison.png](../results/experiments/baseline/figures/training_time_comparison.png) | `training_seconds_mean/std` من evaluation summary | Method/mode / seconds | جديد؛ planning 0.0244 s، Q 0.8236 s، R 1.6824 s؛ صفين R بيعرضوا نفس training |
| [seed_variability.png](../results/experiments/baseline/figures/seed_variability.png) | `evaluation_summary.csv`؛ `win_rate_std` و`mean_discounted_return_std` و`mean_total_reward_std` و`mean_steps_std` | Method/mode / sample SD لكل metric | أربع panels تبدأ من الصفر. الـ zero له marker وlabel، والبيانات الناقصة أو run بـ seed واحدة تظهر `N/A`. |
| [baseline_vs_tuned.png](../results/experiments/benchmark/figures/baseline_vs_tuned.png) | `comparison_summary.csv` للأرقام وbenchmark manifest لمطابقة الإعدادات | Method/mode / paired rewards، ثم tuned minus baseline | الرسم العلوي يعرض القيم جنب بعض، والسفلي فيه zero reference line وlabels للفرق، بما فيه الصفر. الـ REINFORCE greedy وstochastic ظاهرين منفصلين. |

الأرقام لأوّل وآخر 100 محسوبة من [baseline per-seed CSVs](../results/experiments/baseline/runs/). الـ legacy training وconvergence exports موجودة في Git عند `ee78b66:results/figures/`. [المجلد الحالي](../results/figures/) فيه `environment_map.png` و`state_transition.png` و`environment_flowchart.png` من environment diagrams، والـ experiment plotter بيسيبهم زي ما هم. الـ benchmark بيطلع الـ 11 plot لكل variant وواحد مشترك. الـ smoke labeling والـ warning عند budget أصغر من window متطبقين. التحقق شمل PNG metadata وCSV-derived points و[plot tests](../tests/test_plots.py). الـ zero-delta markers موجودة، والـ variability بتشمل discounted return. الـ error bars بتوصف التشتت عبر seeds. حاليًا الـ planner plot بيمثل أول seed والـ training-time chart بيكرر R لكل eval mode.

## Tuning results

عشان نختبر هل الـ defaults ممكن تتحسن على tuning seeds مستقلة. كل candidate اتدرّب 10,000 episode لكل seed من 45–47 واتقيّم 100 مرة لكل policy mode. Q search sequential على alpha ثم decay ثم epsilon floor، وبيجرب تغيير واحد في كل stage حول incumbent. R search على learning rate. الـ criterion lexicographic: أعلى win rate، وبعدها أعلى mean discounted return، وبعدها أقل win-rate SD. عند exact tie يتحفظ incumbent. Q score greedy وR score stochastic. كل السطور اللي اتسجلت موجودة هنا. الـ Q01 reuse في تلات stages لنفس configuration يفسّر 13 stage rows و11 distinct configurations.

| Method | Stage | Tested value | Candidate | Win rate | Discounted return | Win-rate SD |
|---|---|---:|---|---:|---:|---:|
| Q | Alpha | 0.10 | Q01 | 100% | 67.764 | 0 pp |
| Q | Alpha | 0.05 | Q02 | 100% | 67.764 | 0 pp |
| Q | Alpha | 0.20 | Q03 | 100% | 67.764 | 0 pp |
| Q | Epsilon decay | 0.9995 | Q01 | 100% | 67.764 | 0 pp |
| Q | Epsilon decay | 0.9990 | Q04 | 100% | 67.764 | 0 pp |
| Q | Epsilon decay | 0.9998 | Q05 | 100% | 67.764 | 0 pp |
| Q | Epsilon floor | 0.05 | Q01 | 100% | 67.764 | 0 pp |
| Q | Epsilon floor | 0.01 | Q06 | 100% | 67.764 | 0 pp |
| Q | Epsilon floor | 0.10 | Q07 | 100% | 67.764 | 0 pp |
| R | Alpha | 0.010 | R01 | 100% | 64.912 | 0 pp |
| R | Alpha | 0.001 | R02 | 93.33% | 62.786 | 4.73 pp |
| R | Alpha | 0.005 | R03 | 99.67% | 67.503 | 0.58 pp |
| R | Alpha | 0.020 | R04 | 66.67% | 38.509 | 57.74 pp |

Q01 وR01 اتختاروا. Q alternatives تعادلوا، وR03 كان أعلى في discounted return، لكن R01 فاز في الـ primary metric. الاختيار مطابق للـ defaults ومفيش hyperparameter gain مثبت. الـ tables الحديثة بتوضح ليه default اختيار منطقي تحت الـ criterion ده، مع احتمال اختلاف الاختيار لو المشروع غيّر objective في تجربة مستقبلية. [Tuning manifest](../results/experiments/tuning/experiment_config.json) · [Candidate rows](../results/experiments/tuning/evaluation_summary.csv) · [Per-candidate folders](../results/experiments/tuning/candidates/) · [Selected config](../results/experiments/tuning/selected_config.json)

## Performance tables

كل الـ full experiments على نفس 5×5 board وapproved start واحد وcap 60 وgamma 0.95. الـ training table بيحسب mean across runs، والـ win rates من training policies أثناء التعلم.

### Checked-in two-episode sample vs full training

| Dataset | Method | Episodes per seed | Seeds | Mean training reward | Training wins | Mean apples | Curves |
|---|---|---:|---|---:|---:|---:|---|
| Legacy sample | Q | 2 | 42 | −20.00 | 0% | 0 | نقطتين |
| Legacy sample | R | 2 | 42 | −21.00 | 0% | 0 | نقطتين |
| Pre-change full original | Q | 10,000 | 42–44 | 55.09 | 52.78% | 1.985 | episode logs، مفيش PNG في folder |
| Pre-change full original | R | 10,000 | 42–44 | 102.31 | 87.17% | 2.700 | episode logs، مفيش PNG في folder |
| Instrumented full baseline | Q | 10,000 | 42–44 | 55.09 | 52.78% | 1.985 | multi-seed |
| Instrumented full baseline | R | 10,000 | 42–44 | 102.31 | 87.17% | 2.700 | multi-seed |

الـ full original والـ baseline عندهم نفس outcomes لكل من 60,000 matched rows. الفرق بين الحلقتين والـ full runs بيبين تأثير budget والـ sampling. مقارنة نفس budget ونفس seeds هي اللي بتختبر إذا instrumentation غيّرت السلوك. الـ original full greedy evaluation حقق 100% و120 reward للتلاتة عند 100 eval episodes لكل seed. متوسط runtime الأصلي للتخطيط/Q/R كان نحو 0.0225/0.6433/1.1931 ثانية. الـ instrumented baseline greedy برضه كله 100% و120، والـ R stochastic كان 99.67% و119.58. الـ historical tracked evaluation تجربة إضافية بـ 5 seeds، موجودة في مصدر مستقل. `ee78b66:results/metrics/q_learning_episodes.csv` · `ee78b66:results/metrics/reinforce_episodes.csv` · `ee78b66:results/figures/training_learning_curves.png` · [Original manifest](../results/experiments/original/experiment_config.json) · [Original eval](../results/experiments/original/evaluation_runs.csv) · [Baseline manifest](../results/experiments/baseline/experiment_config.json) · [Training summary](../results/experiments/baseline/training_summary.csv) · [Eval summary](../results/experiments/baseline/evaluation_summary.csv) · `ee78b66:results/metrics/evaluation_summary.csv`

### Baseline vs selected on paired benchmark

نفس seeds 48–50، لكل learner 10,000 training episodes ولكل policy mode 100 evaluation episodes. `baseline/` داخل benchmark هو الـ fresh paired default، و`historical_baseline_summary.csv` نسخة reference بنتائج seeds 42–44.

| Method / policy | Wins baseline → selected | Reward baseline → selected | Discounted return baseline → selected | Training or planning sec baseline → selected |
|---|---|---|---|---|
| Value Iteration greedy | 100% → 100% | 120 → 120 | 67.764 → 67.764 | 0.0227 → 0.0221 |
| Q greedy | 100% → 100% | 120 → 120 | 67.764 → 67.764 | 0.7214 → 0.7084 |
| R greedy | 100% → 100% | 119.33 → 119.33 | 65.481 → 65.481 | 1.2298 → 1.2470 |
| R stochastic | 100% → 100% | 119.33 → 119.33 | 65.481 → 65.481 | shared REINFORCE models |

كل performance deltas صفر. الـ runtime فرق wall-clock بين runs بإعدادات متطابقة، ومفيش دليل إن تغير algorithm عمل speedup. [Benchmark config](../results/experiments/benchmark/experiment_config.json) · [Paired comparison](../results/experiments/benchmark/comparison_summary.csv) · [Paired baseline eval](../results/experiments/benchmark/baseline/evaluation_summary.csv) · [Historical summary](../results/experiments/benchmark/historical_baseline_summary.csv)

### Final algorithm comparison

الأرقام الجاية من **selected variant** على seeds 48–50، 100 evaluation episodes لكل seed/mode. العنوان بيحدد metric من training أو evaluation. REINFORCE stochastic في نفس التجربة حقق نفس الأرقام المعروضة لكل performance metric، ومتوسط evaluation time كان 0.0085 ثانية لكل 100 episode مقابل 0.0077 للـ greedy.

| Metric | Value Iteration greedy | Q-Learning greedy | REINFORCE greedy |
|---|---:|---:|---:|
| Evaluation mean reward | 120.00 | 120.00 | 119.33 |
| Evaluation mean discounted return | 67.764 | 67.764 | 65.481 |
| Evaluation win rate | 100% | 100% | 100% |
| Evaluation mean apples / steps | 3 / 13.00 | 3 / 13.00 | 3 / 13.67 |
| Evaluation mean interactions per seed | 1,300 | 1,300 | 1,366.67 |
| Evaluation runtime per seed, s | 0.0050 | 0.0070 | 0.0077 |
| Evaluation reward SD across seeds | 0 | 0 | 1.155 |
| Evaluation discounted return SD across seeds | 0 | 0 | 3.954 |
| Evaluation win-rate SD across seeds | 0 pp | 0 pp | 0 pp |
| Planning/training sec per seed | 0.0221 | 0.7084 | 1.2470 |
| Sampled training interactions per seed, mean | 0 | 104,176 | 96,886 |
| Training mean reward / win rate | N/A | 53.02 / 51.09% | 59.09 / 56.92% |
| First successful training episode, seeds 48 / 49 / 50 | N/A | 978 / 1,070 / 1,449 | 838 / 8,174 / 2,147 |
| Interactions through first training win by seed | N/A | 4,459 / 4,804 / 7,392 | 5,010 / 27,161 / 6,186 |
| Last 100 training episodes mean win rate | N/A | 81% | 100% |

REINFORCE seed 48 جاب reward 118 في 15 step مقابل 120 في 13 step لـ seeds 49 و50. في full baseline 42–44، أول win interactions كانت Q: 5,288/3,755/8,565 وR: 5,583/3,588/5,136. الأولوية بتتغير مع seed set، وfirst win نقطة عيّنة واحدة مش metric استقرار. [Selected evaluation summary](../results/experiments/benchmark/tuned/evaluation_summary.csv) · [Selected evaluation runs](../results/experiments/benchmark/tuned/evaluation_runs.csv) · [Selected training summary](../results/experiments/benchmark/tuned/training_summary.csv) · [Full report](../reports/algorithm_comparison.md)

## Experiment directories

الـ statuses دي مبنية على manifests والملفات الموجودة. قارنت manifests كاملة وrows التقييم بعد استبعاد timing fields للـ duplicate pairs، وكانت متطابقة. وجود نفس results بيأكد reproducibility للـ eval المقاس، مع runtime مختلف.

| Directory | Origin and content | Use in report / app / archive |
|---|---|---|
| [original](../results/experiments/original/) | pre-change API runs 42–44؛ manifest، training logs لكل seed، greedy evaluation runs؛ 0 models/0 PNG | احتفظ بيه لإثبات same-budget before؛ مفيش model للـ app |
| [smoke](../results/experiments/smoke/) | 10/5 seed 42؛ full modes، 3 models و11 PNG | integration evidence، ينفع demo path لكن policy قصيرة وضعيفة؛ قابل للأرشفة بعد حفظ evidence |
| [smoke_02](../results/experiments/smoke_02/) | نفس manifest والـ non-timing eval لـ smoke؛ 3 models و11 PNG | duplicate في evidence النهائي؛ أرشفه اختياريًا؛ التطبيق يقرأه بس لو حد اختاره |
| [baseline](../results/experiments/baseline/) | instrumented defaults 42–44؛ 9 models و11 PNG وfull CSVs | مصدر تقارير ورسوم أساسي؛ app ممكن يختاره بـ seed |
| [baseline_31168](../results/experiments/baseline_31168/) | نفس manifest والـ non-timing eval لـ baseline؛ 9 models و11 PNG | duplicate protocol؛ suffix مش دليل على seed أو author؛ قابل للأرشفة |
| [tuning](../results/experiments/tuning/) | 11 distinct candidates وper-seed metrics وselected JSON؛ الحفظ والرسم ماكانوش مفعّلين | يحتفظ بالـ score provenance وinput للـ benchmark؛ مفيش saved models في run ده |
| [benchmark](../results/experiments/benchmark/) | paired baseline وtuned بـ seeds 48–50، 18 models و23 PNG وhistorical/comparison CSVs | المصدر النهائي والـ recommended GUI model path هو `benchmark/tuned` مع seed 48 |

التطبيق مابيختارش أي experiment أو seed تلقائيًا؛ الاختيار بالـ CLI. التسليم المبسّط يحتفظ بـ `original/` لإثبات الـ before، `baseline/`، `tuning/` و`benchmark/`، وممكن يرفق `smoke/` كـ integration evidence. وفر كل model directories اللي GUI هتحتاجها لو هتسلّم demo جاهز، واترك الـ duplicate folders كـ archive عند الرغبة. مفيش نقل أو حذف اتعمل في المراجعة دي.

## Tests

الـ coverage الأصلي شمل transitions/action space/rewards/truncation، determinism، Bellman planning and convergence، TD updates/epsilon، Softmax/gradients، evaluation aggregation وpurity، model IO، plots وPygame. `tests/test_integration.py` نفسه TODO-only. الحالات الجديدة موجودة في الملفات دي:

| Test | What it verifies |
|---|---|
| [test_smoke_round_trip_and_plots_without_retraining](../tests/test_experiments.py#L17) | CLI smoke لثلاث methods وseedين، explicit episode/eval budgets، config overrides، saved models، epsilon وزيادة interaction count، VI discounted return، stochastic purity، إعادة الرسم من غير تعديل CSV، ورفض إعادة استخدام root |
| [test_tune_and_paired_benchmark_cli](../tests/test_experiments.py#L56) | candidate selection output، benchmark pairing، رفض overlap مع tuning seeds، historical baseline copy، وmodels للـ variants |
| [test_capped_plan_cannot_produce_a_model](../tests/test_experiments.py#L76) | cap=1 يسيب residual row بـ elapsed فاضي ويوقف قبل model output |
| [test_rejects_invalid_state_coordinates](../tests/test_model_io.py#L160) | أربع cases بتعدل model JSON إلى `-1`، `5`، `1.25`، `true` وترفضهم |

الـ tests الأصلية للـ persistence بتتأكد من الثلاث algorithms وround-trip وwrong model/config/version وnon-finite values. بعض schema validation branches والـ atomic file write مش متغطية بحالة اختبار جديدة مخصصة. الـ actual benchmark artifacts اتستخدموا في جولة التحسين السابقة في headless playback. الـ audit الحالي تحقّق من commands والـ full suite والـ artifacts من غير فتح نافذة interactive.

| Test run | Result |
|---|---|
| Historical before instrumentation | 240 passed |
| Historical previous final suite | 247 passed، 1 warning |
| Fresh audit run، PowerShell وunique `--basetemp` | **247 passed، 0 failed، 0 errors، 1 warning، 10.59 s** |

التحذير من `pygame/pkgdata.py` عن `pkg_resources` deprecation. أمر الاختبار استخدم `-p no:cacheprovider` واسم GUID تحت `$env:TEMP`. مفيش Windows permission أو account changes.

## Team ownership

| Team member | Affected files | Implemented improvements | Actual impact | Verification |
|---|---|---|---|---|
| Hany | `environment/*`, `configs/settings.py` | Codex أضاف experiment defaults في settings؛ game/rewards ثابتة | نفس البيئة وbudgets مركزية | environment tests وconfig manifests |
| Hoda | `agents/value_iteration.py` وplanner integration في trainer/runner | Codex صحّح sweep reporting وحمى model export بعد cap | نفس solution وruntime reporting أدق | standalone planner وcap regression |
| Basmala | `agents/q_learning.py`, `training/*`, `main.py`, persistence/integration tests | Codex أضاف TD diagnostics وCLI وsafe model writes | measurable runs وsafer artifacts | 60,000 row parity، round-trips وCLI tests |
| Jowairya | `agents/reinforce.py`, `evaluation/evaluate.py` | Codex أضاف entropy وdual-mode eval وmetrics | visibility في policy behavior عبر seeds | baseline وbenchmark reports، evaluation purity |
| Mohamed | `visualization/plots.py`, `visualization/renderer.py`, `main.py` | Codex أضاف seed plots وexperiment path للـ UI | curves مفيدة وplayback لنفس models | plot/UI suites وartifact metadata |

الـ previous core implementations والتصميم الأصلي مساهمات الفريق. الجدول بيحدد review ownership للتعديلات الجديدة.

## Project structure

الشجرة بتعرض الملفات المهمة، وتجميع artifacts المتكررة واختبارات الـ suite. الـ labels بتقارن بـ HEAD، وملفات الفريق القديمة المحذوفة مسبقًا مش جزء من الملفات الحالية.

```text
Snake-AI-Reinforcement-Learning-Simulator/
├── .gitignore [MODIFIED]
├── main.py [MODIFIED]
├── requirements.txt [UNCHANGED]
├── snake-issues-backup-20261128-191708.json [UNCHANGED]
├── agents/
│   ├── q_learning.py [MODIFIED]
│   ├── reinforce.py [MODIFIED]
│   └── value_iteration.py [UNCHANGED]
├── assets/ [UNCHANGED]
├── configs/
│   ├── __init__.py [UNCHANGED]
│   └── settings.py [MODIFIED]
├── docs/
│   ├── project_improvements.md [NEW]
│   ├── experiment_pipeline.md [NEW]
│   ├── evaluation.md, q_learning.md, reinforce.md [MODIFIED]
│   ├── issue-18-learning-curves.md, issue-21-pygame-interface.md [MODIFIED]
│   └── value_iteration.md, environment_rules.md, environment_diagrams.md,
│       deterministic_transition.md, images/ [UNCHANGED]
├── environment/
│   └── __init__.py, game.py, snake_env.py [UNCHANGED]
├── evaluation/
│   └── evaluate.py [MODIFIED]
├── reports/
│   ├── algorithm_comparison.md [NEW]
│   └── environment_report.md [UNCHANGED]
├── results/
│   ├── figures/ [ENVIRONMENT PNGs UNCHANGED; 2 LEGACY PNGs ABSENT]
│   ├── metrics/ [ENVIRONMENT TEST LOG UNCHANGED; 7 LEGACY CSVs ABSENT]
│   └── experiments/ [NEW GENERATED ARTIFACTS, IGNORED]
│       ├── original/, smoke/, smoke_02/
│       ├── baseline/, baseline_31168/, tuning/
│       └── benchmark/{baseline,tuned,figures}/
├── tests/
│   ├── test_experiments.py [NEW]
│   ├── test_model_io.py [MODIFIED]
│   └── remaining test files [UNCHANGED]
├── training/
│   ├── experiments.py [NEW]
│   └── train.py, model_io.py [MODIFIED]
├── utils/
│   └── __init__.py, helpers.py [UNCHANGED]
└── visualization/
    ├── environment_diagrams.py [UNCHANGED]
    └── plots.py, renderer.py [MODIFIED]
```

`agents/` فيه algorithms، `environment/` للـ transitions وlive game، `configs/` للـ rules/defaults، `training/` للـ orchestration والـ persistence، و`evaluation/` للـ policy measurements. `visualization/` للـ figures والـ playable renderer، `assets/` للـ branding، `utils/` للـ helpers، `results/` للـ data والرسوم، `tests/` للتحقق، و`docs/` و`reports/` للتفسير والنتائج.

```mermaid
flowchart LR
    CFG["configs/settings.py"] --> ENV["environment/game.py and snake_env.py"]
    CFG --> AG["agents: Value Iteration, Q-Learning, REINFORCE"]
    EXP["training/experiments.py"] --> TR["training/train.py"]
    TR --> AG
    AG --> ENV
    EXP --> IO["training/model_io.py"]
    EXP --> EV["evaluation/evaluate.py"]
    EV --> ENV
    EV --> AG
    IO --> JSON["Saved inference JSON"]
    JSON --> EV
    TR --> CSV["Per-run CSVs"]
    EV --> CSV
    CSV --> PL["visualization/plots.py"]
    PL --> PNG["Experiment figures"]
    MAIN["main.py"] --> UI["visualization/renderer.py"]
    JSON --> UI
    UI --> ENV
    AS["assets/"] --> UI
```

## Reproduction

الأوامر من project root. الـ test commands بتستخدم temp path جديد، والـ experiment commands بتكتب تحت root جديد لأن الـ runner بيرفض overwrite. الـ CMD block للـ interactive CMD. نفس الأوامر بـ paths نسبية تشتغل في PowerShell مع تغيير تعريف المتغير والـ references.

### Windows CMD

```cmd
set "RUN=results\experiments\repro-%RANDOM%-%RANDOM%"
python -m pytest -v --basetemp="%TEMP%\SnakePytest-%RANDOM%-%RANDOM%" -p no:cacheprovider
python -m training.experiments --mode smoke --algorithms value_iteration q_learning reinforce --episodes 10 --evaluation-episodes 5 --seeds 42 --output-dir "%RUN%\smoke" --save-models --generate-plots
python -m training.experiments --mode baseline --algorithms value_iteration q_learning reinforce --episodes 10000 --evaluation-episodes 100 --seeds 42 43 44 --progress-every 500 --moving-average 100 --output-dir "%RUN%\baseline" --save-models --generate-plots
python -m training.experiments --mode tune --algorithms q_learning reinforce --episodes 10000 --evaluation-episodes 100 --seeds 45 46 47 --progress-every 500 --output-dir "%RUN%\tuning"
python -m training.experiments --mode benchmark --algorithms value_iteration q_learning reinforce --episodes 10000 --evaluation-episodes 100 --seeds 48 49 50 --config "%RUN%\tuning\selected_config.json" --baseline-dir "%RUN%\baseline" --output-dir "%RUN%\benchmark" --save-models --generate-plots
python -m training.experiments --mode plots --output-dir "%RUN%\benchmark" --moving-average 100
python -m agents.value_iteration
python main.py --experiment-dir "%RUN%\benchmark\tuned" --seed 48
```

### PowerShell

```powershell
$run = Join-Path 'results/experiments' ('repro-' + [guid]::NewGuid().ToString('N'))
$scratch = Join-Path $env:TEMP ('SnakePytest-' + [guid]::NewGuid().ToString('N'))
python -m pytest -v --basetemp "$scratch" -p no:cacheprovider
python -m training.experiments --mode smoke --algorithms value_iteration q_learning reinforce --episodes 10 --evaluation-episodes 5 --seeds 42 --output-dir "$run/smoke" --save-models --generate-plots
python -m training.experiments --mode baseline --algorithms value_iteration q_learning reinforce --episodes 10000 --evaluation-episodes 100 --seeds 42 43 44 --progress-every 500 --moving-average 100 --output-dir "$run/baseline" --save-models --generate-plots
python -m training.experiments --mode tune --algorithms q_learning reinforce --episodes 10000 --evaluation-episodes 100 --seeds 45 46 47 --progress-every 500 --output-dir "$run/tuning"
python -m training.experiments --mode benchmark --algorithms value_iteration q_learning reinforce --episodes 10000 --evaluation-episodes 100 --seeds 48 49 50 --config "$run/tuning/selected_config.json" --baseline-dir "$run/baseline" --output-dir "$run/benchmark" --save-models --generate-plots
python -m training.experiments --mode plots --output-dir "$run/benchmark" --moving-average 100
python -m agents.value_iteration
python main.py --experiment-dir "$run/benchmark/tuned" --seed 48
```

### Save and load without training again

`--save-models` في benchmark command بيحفظ نتيجة التدريب، والـ runner بيمررها للـ loader قبل التقييم. الأمر ده يقرأ Q model الموجود بالفعل، ويطبع greedy action للبداية. أمر الـ GUI اللي بعده يحمّل التلاتة من نفس experiment seed. الاتنين ينفعوا في CMD وPowerShell.

```text
python -c "from training.model_io import load_model; from environment.snake_env import SnakeEnv; m=load_model('results/experiments/benchmark/tuned/runs/q_learning/seed_48/models/q_learning.json'); print(m.greedy_action(SnakeEnv().reset()[0]).name)"
python main.py --experiment-dir results/experiments/benchmark/tuned --seed 48
```

لو عندك flat directory فيه الملفات التلاتة المسماة `value_iteration.json` و`q_learning.json` و`reinforce.json`، أمر `python -m visualization.renderer --model-dir path/to/models` لسه مدعوم. فحصت `--help` للـ runner والـ GUI، وشغّلت الاختبارات والـ standalone planner في المراجعة. أمر تحميل الـ model رجّع `STRAIGHT`. أوامر البروتوكول الكامل مبنية على manifests والـ runs الموجودة. [Experiment runner source](../training/experiments.py) · [Renderer CLI](../visualization/renderer.py#L316)

## Conclusions and readiness

1. **Essential** فصل outputs، config/seed manifests، تصحيح DP timing، strict coordinate parser وevaluation modes.
2. **Optional** diagnostics التفصيلية، additional plots وGUI experiment-dir؛ بتسهّل الفهم والعرض.
3. **Algorithm performance** مفيش measured gain من instrumentation أو tuning. 60,000 episode outcomes متطابقة في original/full baseline والـ paired scores متساوية.
4. **Reliability** explicit arguments، capped-plan handling، strict artifact parsing، safe file replacement وأربع coordinate regression cases.
5. **Fairness** نفس start schedule والـ rules والـ budgets داخل المقارنات، independent tuning seeds، fixed policies وpaired benchmark seeds.
6. **Visualization** منحنيات مستقلة للـ training والـ DP، smoothing عبر الزمن وseed spread قابل للقراءة، وzero-delta evidence للـ tuning.
7. **Unchanged algorithms** Value Iteration core وtabular Q-Learning وvanilla REINFORCE. مفيش clipping أو variance-reduction implementation.
8. **Tuning value** دعم اختيار الـ defaults تحت معيار win-rate-first. عرض trade-off لدى R من غير performance gain مثبت.
9. **Best measured criteria** التلاتة تعادلوا في benchmark win rate. Value Iteration وQ-Learning أعلى greedy reward/discounted return. Value Iteration الأقل wall-clock باستخدام full model. بين الـ learners، Q أقل final benchmark training wall-clock ووصل لأول win بعد interactions أقل في المتوسط على 48–50، وR وصل لأول win بتفاعلات أقل على 42–44 وحقق أعلى final training-window win rate في الاتنين.
10. **Limitations** start واحد وثلاث seeds لكل phase، repeated greedy trajectories، model access في التخطيط، timings مرتبطة بالـ machine، artifacts inference-only، والـ tuning space محدود.
11. **Submission** مفيش implementation blocker للـ scope الحالي. لو الـ rubric بيطلب generalization، هتحتاج approved additional starts أو boards وprotocol جديد. لو الـ deliverable نسخة مستقلة، جهّز model artifacts واعمل interactive demo check على جهاز التسليم.

### Checklist

- [x] Audit مبني على Git + source + artifacts.
- [x] Full current test suite نجحت في isolated temp.
- [x] Planner regression والأرقام اتأكدوا فعليًا.
- [x] Original reference وfull baseline وtuning وpaired benchmark موجودين.
- [x] Saved inference policies والـ read commands موثّقين.
- [x] Figures والـ exact source CSVs مربوطين.
- [ ] Test تشغيل النافذة interactive على جهاز التسليم لو العرض هيتعمل عليه.
- [ ] ضمّ model files للـ submission bundle لو مطلوب تشغيله بدون تدريب؛ `results/experiments/` ignored.

## Academic discussion

| Professor question | Short answer |
|---|---|
| إيه بالظبط اللي اتحسن؟ | Workflow بيربط train/plan وsave/reload وevaluation وplots، مع diagnostics وعزل runs وschema validation. |
| ليه الرسم القديم كان نقطتين وnegative؟ | الـ inputs كانوا حلقتين لكل learner وكلهم no-win. سجل Git بيثبت حجم العينة، وأمر التشغيل الأصلي مش محفوظ. |
| ليه 10,000 episode؟ | ده default comparison budget ومكّننا نشوف learning بعد الـ early failures. مثال seed 49 حقق أول win عند 8,174. |
| ليه أكتر من seed؟ | عشان نعرف sensitivity للـ stochastic training بدل الاعتماد على trajectory من run واحد. |
| ليه فضلتوا الـ original hyperparameters؟ | Q candidates اتعادلوا. في REINFORCE، 0.01 كسب في win rate، والـ criterion بيديله الأولوية. |
| Baseline وbenchmark فرقهم إيه؟ | Baseline قياس defaults بـ seeds 42–44. Benchmark يقارن الـ defaults والـ selected جنب بعض على نفس seeds جديدة 48–50. |
| ليه Value Iteration سريع هنا؟ | بيستخدم known transition model على 381 state وcache و18 sweeps. Q وR لازم يجمعوا training trajectories. |
| ليه Q training wins أقل من greedy؟ | training فيه early learning وepsilon exploration لآخر budget، والتقييم بيستخدم final greedy policy. |
| ليه R sensitive للـ seed؟ | sampled trajectories بتحدد الـ gradients والـ actions اللي تتقوّى. شُفنا أول win عند 838 في seed 48 وعند 8,174 في seed 49. |
| إزاي المقارنة عادلة؟ | نفس البيئة والـ rules والـ starts والـ eval budgets، وpaired seeds بين configs. بنصرّح إن planner عنده model كامل. |
| إزاي الـ saved model بيشتغل؟ | JSON v1 بيجمع state keys وtable/logits/actions وconfig وmetadata. بيتراجع ويتحمّل للـ evaluation أو game من غير training. |
| إزاي اتأكدتوا من correctness؟ | 247 tests، independent VI regression، 60,000 episode parity، وsave/load round-trips وتقييم على seeds منفصلة. |
| هل 100% معناها generalization؟ | على approved start واحد، greedy policy deterministic ممكن تكرر نفس المسار 100 مرة. النتيجة تخص الـ setup الحالي. |
| ليه الـ differences كلها صفر في baseline-vs-tuned؟ | الـ configs والـ rewards متطابقة. الرسم العلوي بيعرض القيم الفعلية والسفلي بيعرض فرق صفر لكل mode. |
