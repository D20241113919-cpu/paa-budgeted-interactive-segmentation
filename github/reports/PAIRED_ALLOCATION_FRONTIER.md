# Equal-repeat diagnostic frontier and scope

Under an equal-r allocation with m images and n = m × r total starts, the exact joint sampling variance for a fixed contrast reduces to

    V(m | n) = (B − W/K)/m + (W+U)/n − B/N.

B and W use finite-sample variance denominators; U is variance over the seed distribution, with one weighted random seed per sampled start. Thus for equal n and no cost differences, the sign of B − W/K identifies which direction is beneficial in this restricted family. U adds noise but does not affect this restricted comparison when n is fixed. With N=3 and K=5, translating both finite variances to population-denominator definitions recovers the older independent-analyzed threshold B_population < W_population/6 for Deep. This does not assume the threshold transfers across stratum weights or architectures.

For a single group with a simple serial time model, a per-image cost e and per-path cost c, let T be the post-pilot cap. Substitute n=(T-em)/c. For A=B−W/K>0, e>0 and W+U>0 the smooth stationary point satisfies (T−em)/m = sqrt((W+U)ce/A). Bounds, integer counts, seed law, path/caching variation and paired choice weights can change the optimal feasible action. No target variance should be used for deployment. The implemented finite integer scheduler—not this relaxation—chooses the actual schedule. This is a diagnostic special case of established multistage sampling, not a universal optimal allocation or new theorem of classification.
