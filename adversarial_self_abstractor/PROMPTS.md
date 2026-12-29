# Verbatim User Prompts — `adversarial-self-abstractor`

Per `AGENTS.md`, verbatim user prompts that guided this branch:

1. > can you improve on the genint approach on motifscan? I want to preserve motif co-occurrence and spacing and orientation preferences, in addition to individual motif occurrence. I also want some kind of smoothing, where motif spacing and orientation is estimated from weaker matches if there are not enough matches to get reliable counts. User defined parameters for this. The overall idea "mission" for this branch, is to build an interpretable, generative model for TF binding and sequence to expression, which can be investigated by end-to-end learning to check if AI can tell the output from the input. Ultimately, the AI would write the generative interpretable model until it can no longer distinguish the input from output, self-extracting the features and the weights to an interpretable model. Where relevant, use also the self-extracting-networks repo (or do you think this project belongs there?). Discuss first

2. > 1. your suggestion seems good
   > 2. yes
   > 3. have both approaches, it will be difficult to preserve the affinities. think how to correct for the undersampling in a principled way. undersample intentionally to see what the problems are. note that motifs can be spaced both with respect to each other, and a position like TSS. this needs to be included
   > 4. yes, for example like tfin3d repo. start with PWMs, but go with .adm and use structure to help like .pfmc2 or .admc2 also
   > 5. synthetic first, and some cases like Sahu
   >
   > So just to restate, the overall objective is: build generative AI models, and biophysically based generative models in such a way that the AI model tries to:
   > 1) detect errors made by or features lacking in the biophysical model, and then
   > 2) agentically code and improve the biophysical model, and
   > 3) advise which large-scale experiments would optimally improve both models
   > The models will be used to understand gene expression, and protein affinity to other proteins and DNA. These will also be combined to models predicting gene expression from DNA sequence.
   > Generative design is used to enable comparison of models to each other, and to design the experiments that would optimally improve themodels.

3. > OK, I like genint-syntax (genint stands for generative interpretable). But would Self-Extracting-Generative-Model or self-abstracting-by-distillation-to-interpretable-model or something be better name for the branch in self-abstracting-networks, suggest please

4. > adversarial-self-extractor? this could also be done with 2 black boxes, no?

5. > OK, build now, use both biophys and end-to-end as the other side, end-to-end as the one that generates the feed to the adversarial constructor

6. > or should it be self-abstractor? to fit the repo?

7. > OK, commit this, and continue along. if you need to commit to motifscan, give me the diff and commit message once we are bit farther along (before that keep the diff or helper scripts in the self-abstracting-network as backup)

8. > is the adversarial process now set up so that it can be triggered by prompt of the style "run the adversarial-self-abstractor for [X]", and the model would run the generator, build AI to discriminate and attempt to build better biophysics based generator? The idea is to have auftragstaktik (please forgive my German spelling, few years from school) here too, next model will be better, and the overall frame is general way to distill from black box model to mechanistic model = whiten the black box and leave it empty (that is the mission here).

9. > yes please, and run 1 iteration to test (keep older iterations of course if it goes off track). and give me prompt to give other models please

10. > OK, load the prompt. Is the militaristic framing helpful, will the models understand or can it take them off the target?

11. > OK,  fix this please

12. > OK, and is the structure now flexible, so if I want to run it for DMS data on proteins, does it adapt well? should the model generate ensebles of biophysical models first when booting a new research area?

13. > OK, is it better to start from literature search? I would think best would be indepedent discovery, with collegial rule, so if it discovers something already known, cite it in the report. be careful in adapting published works, this can bias direction. my colleague said, "I dont read papers, I write them". That is bit brash, but has a point. If we indepently, from first principles arrive at a known direction, this is better than taking what is known. Can you add this. But collegial is key for science also, so even if independently discovered, we should cite prior art. Prior theory can also be useful, but is already embedded in LLMs so tends to be specialist

14. > OK, can we now build some early stuff for the DMS on protein domains?

15. > can you try a simple run using domainome dataset? or some other well structured dataset?

16. > you, please run one more round to test if the self-abstraction principle works. then write short pdf report, for the DMS part, in style of Lehner and Rocklin labs, human readable, no dense prose please. Sign it and add the relevant prompts

17. > look at the self-abstracting networks repo, is the principle listed under adversarial-self-abstractor the general learning principle, or does it need to be expanded to form a general optimally compressing learner / predictor

18. > I care about the end result, will it yield optimally compressed predictive model?

19. > OK, can you commit this to that branch, and note to main. Add relevant citations, no novelty claims

20. > can you read the new additions from the other thread and redo 1 more round, report again. here, comment also if it works, and how well if yes

21. > can you write the report in less dense prose, so that a general reader would understand the main points, and a specialist the new discoveries? add this to the repo instructions for reports, I like 3 or 4 page PDF with this structure, figures in Nature style. redo the pdf please

22. > add also that style should be familiar to domain experts to the instruction

23. > OK, can you do the math and lean4 now. Specifically, can you show that the adversarial self abstractor is optimal in the general case, and the loop cannot be compressed to simpler self-abstracting forms except in special cases. This could be right intuitively, if not find path forward from the theory

24. > OK, do we need more theory, or is this the learning theory, I mean all of it?

25. > OK, add, and should we need to adapt the findings to the practical runner?

26. > I want the theory because I think theory helps to push through the fog. So lets work on the theory more. Solve the easy parts, the, generate mission statements for the hard parts. Just meta our repos

27. > if we need some deep math, do not worry, the cavalry is on the way, we just need to wait until september for the winged hussars or something

28. > is the cavalry is on the way useful for reasoning helper?

29. > OK, please commit both, remember to log the prompts

30. > OK, but lets do the math still, if you can. tell me what is hard. do we need to solve Kolmogorov complexity or something like that?

31. > but remember that in the real world there are no infinities, and lot of this uncomputable stuff assumes infinity or continuum which is in most cases not relevant. approximations can become arbitrarily accurate. can you also check if the model builder is instructed to look at residuals, and identify data points which the AI classifies or predicts better than the biophysical model, then extract features from those. not discretely but continuously etc

32. > OK, try that do we need to update reasoning helper: theory must apply to the practical case? overabstraction to infinite and continuous etc when actual theory that fits model better exists

33. > OK, did you add the heuristic and theory thing also as for others? can you also comment on theory of the residuals. If I have generative interpretable model and generative black box model, the black box can judge the samples and the residual wrongly classified or weighed samples can be used to extract features and weights to feed into the generative interpretable model. is the math different?

34. > please do, do lean4 also

35. > in short, what did we achieve. Also, in another chat, ASA did not discover simple abstractions like PWMs for sequences. why is that and can we improve?

36. > OK, but is there even more higher level reason, I want to identify arbitrary helpful abstractions

37. > yes, can we do this without going full Wolfram, or is that proven optimal by theory? but there must only be certain number of algorithms for a finite set of objects that are different from each other. can we just wolfram them from that direction?

38. > OK, can we implement the FQW with Jacobian and Hessian locally and give it a try, does it find PWMs?

39. > OK, update the repo. Could we separate brute force (FQW-JTH) version we are now building from a version that injects existing knowledge to the interpretable model (EKI, for existing knowledge injector). Either LLM or human could act as the EKI. Mixed is always best, so few rounds of each might be the best way to self-abstract. Also, do we need options if something is too slow, so run simple, FQW-JTH and EKI rounds? or expand the matrix of the FQW-JHT?

40. > OK, can we now try on the same example as before, the DMS? with all modes separately, use the previous results as the oracle for EKI

41. > OK, please merge, is the idea of the other operators that they can run on larger matrices than the wolfram? and can we take something from graph autoseed? hierarchical wolfram on averages, or just mining commonly used algorithms to implant the versions that are too large for the FQW

42. > OK, please add this

43. > OK, thanks, I will ask the other thread to check this on the fiber-seq. but this whole Wolfram algo thing (algos that return the same output given same input) is intuitively related to the prime numbers and Riemann, is it now solved? or am I wrong again?

44. > but we need to use all algos when we can, and useful new ones when we cannot, so related to primes. can you formalise and add to theory, if something is not solved the cavalry is on its way (see reasoning helper).

45. > and Riemann is solved, maybe after your training end date

46. > are you sure this
euclid_library_incompleteness: Euclid's theorem analogue for finite algorithm libraries — for any finite library lib : Fin k → Fin m inside a larger behavioral universe (k < m), an unrepresented irreducible mechanism tStar ∉ im(lib) always exists, proving EKI alone is never permanently complete.
is meaningfully true? it can be much larger space that is needed, that is the Riemann thing, and at some point, we need compressing algos, we already have the graph that can estimate anything

47. > OK, is it now good? do we need more theory?

48. > OK, I guess practice what you preach, we are in the end doing science, so as long as the old simplest model fits, we do more experiments. Can you suggest one that would be discriminating. do the new add-ons to adversarial-self-abstractor slow it down, for example, or is currently not suitable to some domains?

49. > OK, review what the other threads have added, and lets try

50. > please fix and re-run. but careful not to overfit to test

51. > OK, but can we build autoseed type approach inside the MD and enumerate frequent states, and calculate entropy from them, or life during the MD. We need entropy and enthalpy, but I think they can be within-voxel as long as the borders are far enough

52. > OK, add the twin-boltzmann and start with this

53. > OK, please add as candidate solver

54. > OK, but is it beginning to work? for enthalpy and entropy or only one?

55. > OK, push this and try with protein 3D voxels

56. > OK, check what the other thread is doing, and make a plan what to do next

57. > OK, check tfin3d also

58. > OK go on. eventually I think we need total enthalpy and entropy, so both waters and protein, and autoseed if that helps

59. > is the approach used in Morgunova et al 2025 that tracks waters helpful here

60. > OK, please add and cite Helmut, I think he originated the per mut approach, they just helped us on the paper

61. > are we making progress, would adversarial-self-abstractor help, or are we way beyond naive AI model already? check one more time and then go on

62. > OK, the other thread is also working but I do not think this overlaps

63. > OK, beware of overfitting please, and estimate how much MD we need if MD helps

64. > OK, please go on

65. > OK, run this, first leave clear marker on the repo so that the other thread does not overlap


63. > can you review adversarial-self-abstractor? I want to add design as follows, if it is not already there
    > [Recursive, uncertainty-aware scientific discovery system specification (§1-§7) + architecture diagram `docs/recursive_discovery_architecture.png`]

64. > OK, please review the design for clarity and correctness, and if OK, add it to repo. and implement to see if it works in practice


65. > please merge if safe

66. > OK, what to do next?

67. > OK, do all, if something in 3 needs to be done first, before doing 2, do that, otherwise numerical order


68. > OK, go on, but think also, these benchmarks are probably almost completely additive, and the recovery of weak features and resistance to catastrophic errors may be better metrics. Can you think of benchmarks with more epistatic structure? but also keep the power-law distributed feature frequencies


69. > OK, lets try. but should we first add to AGENTS.md the points, so that I do not have to continuously correct R2 as the only summary stat idea. And perhaps also to reasoning helper. Summary statistics compress the data to 1 dimension, do not rely on only one? use multiple statistics, and evaluate catastrophic errors and feature retention etc. Discuss first what to do, if you read the repos, some of this should already be there.

70. > OK, update both repos

71. > OK, please go forward

72. > can you summarise outcome?

73. > OK, what to do next?

74. > OK
