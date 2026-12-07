---
title: "Guess That Sinner"
description: "Can a simple classification model correctly match the Limbus Company Sinner?"
date: 2026-12-06
image: ./assets/banner.png
authors:
  - jimmy
---

<style>
  dim-span {
    opacity: 0.6;
  }

  delta-down {
    color: light-dark(oklch(48% 0.12 150), oklch(83% 0.1 150));
  }

  click-counter button {
    padding: var(--space-3xs) var(--space-2xs);
    border: 2px solid var(--border);
    border-radius: var(--radius-md);
    cursor: pointer;
  }

  img[alt=max] {
    width: 100%;
  }
</style>

## Introduction

For a machine-learning university assignment, I was tasked with creating a blog detailing my findings on a previous assignment, or a side project. I thought it would be a bit boring to reiterate upon past homework, so I decided to create something new. Remembering that on a past assignment we had worked with an image recognition model, I thought I would repurpose it. I decided that I would make a model that would attempt to correctly predict the main cast of playable characters <dim-span>(sinners)</dim-span> from their in-game images. This idea came about, as over the years the art for the new identities have become increasingly complicated, so I was interested in how a simple model would perform. I thought the whole expanded portraits of the sinners with their backgrounds would contain too much noise due to their detailed backgrounds, so I opted for their portraits. In order to collect all 378 portraits, I queried the [Community Limbus Company Wiki](https://limbuscompany.wiki.gg) and separated them by sinner. Understandingly, the data pool is quite small, so my hopes were not too high.

## First Steps

After organizing the images, I made this bar graph to show the count of portraits per sinner:
![max](./assets/bar.png)

Through reworking the previous model and recalculating the best hyperparameters, I ended up with this model:

```py
best_model = make_pipeline(
    StandardScaler(),
    LogisticRegression(C=1000, max_iter=3000, n_jobs=-1)).fit(Z_train, y_train)
```

Tasking the model with scoring the unseen test data, it returned:<br>
``0.28205128205128205``

Which means that the model is roughly 28% accurate with predictions, or correctly predicting 21/76.

This value was quite low, so I dug into the scikit-learn documentation to see what I could implement to improve this score. I discarded the standard scaler and through looking into facial recognition examples, I found out about [PCA](https://scikit-learn.org/1.5/modules/generated/sklearn.decomposition.PCA.html) and [Normalizer](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.Normalizer.html). My model is far too simple to implement facial recognition, so I used the two components to instead morph the vectors to scale them better for the estimator:

```py
best_model = make_pipeline(
    PCA(n_components=Z_train.shape[0], svd_solver="full"),
    Normalizer(),
    LogisticRegression(C=1000, max_iter=3000, n_jobs=-1)).fit(Z_train, y_train)
```

This instead scored:<br>
``0.47368421052631576``

Around 47% accurate, so 36/76 predictions correct, which is much higher than the previous model. This honestly is already above my expectations, as this model parses the entire portraits of the characters, which does contain noise from the differently colored outfits and uncut background. 

## Analysis

Creating a confusion matrix from the test predictions we get:
![max](./assets/matrix.png)

Looking at the downward diagonal, we see that Faust is correctly identified six times, whereas Gregor and Yi Sang share the lowest amount of one correct prediction. Correct predictions on Faust and Ishmael makes sense to me, as they have white and orange hair respectively, which makes them stand out. What is confusing is the following next highest two, which is Meursault and Ryoshu. Meursault and Ryoshu share black hair with Yi Sang and Hong Lu, so I expected them to be pretty hard to identify. Perhaps it is due to Meursault's big ol' forehead and Ryoshu's red eyes giving them distinct features. Don Quixote getting mixed with Sinclair and vice-versa was very predictable as they share very similar hair, which does often make it hard for even me to discern.

Getting a test output of the incorrect predictions:
![image info](./assets/error.png)
<dim-span>(Drawn by me in MS Paint as I am tasked with only using imagery I create)</dim-span>

We see some interesting mismatches. The first one is quite jarring as Outis has brown hair, so the match must be based off the red clothing. The second one makes sense as Yi Sang is wearing the default male outfit underneath his jacket. The third one I can see the reasoning for, as although Ryoshu has black hair, yellow is a prominent color in some of her identities, from fire or lighting in the background. The fourth one is even simpler to break down, as the model definitely saw the abundance of orange and predicted Ishmael.

## Future Steps

If proper facial recognition was implemented this score would be much higher, but that is outside the scope of this project. I think that the underlying feature model [MobileNet-v3-Small](https://huggingface.co/qualcomm/MobileNet-v3-Small) may also be unfit for this task, as it leans more towards realism and objects. I also did find a [face detector script for stylized art](https://github.com/nagadomi/lbpcascade_animeface) that could help with facial isolation, which would help cut out noise even further.

