# Upstream access and release verification — 2026-12-24

The main four-model experiment is reproducible from the directly browsable numerical panel and source tree. No predictor was loaded or executed during this access check. The public repository was anonymously cloned at commit `7a1f7e54e9137ebbafae8691ece143c1a07a16ba`: all 148 listed digests matched, covering the 149-file direct tree including its manifest. The table validator passed 300 scores, 450 gaps, 1,100 fixed-seed rows, 5,400 plans, 320 oracle decompositions and 2,240 paired contrasts. Unit tests: 28 passed, one skipped (optional PyTorch-native archive test).

## Exact upstream bytes

All 13 pinned primary inputs (1,029,582,964 bytes in total) were retrieved from the upstream providers without account credentials and fully hashed; every SHA-256 matched the frozen verifier in `github/paaeval/common.py`. This includes four original image/annotation benchmark archives, the recorded-click table, four model weights and four SAM configuration files. Two pinned source archives were separately checked. These are access-and-integrity checks, not independent model regeneration. No upstream binary or raw human click file is redistributed here.

| Frozen path | Bytes | SHA-256 (matched) | Upstream location |
|---|---:|---|---|
| `inputs/berkeley.zip` | 7,238,260 | `1fdafe037a331a88fc8f4d87c2090bbfb42318d8cdda9f263e8f43c2c7f4c2a7` | [download](https://drive.usercontent.google.com/download?id=1yStolKW8AnS5rYm3VhgnID_XReNCXbEJ&export=download&confirm=t) |
| `inputs/clicks.csv` | 60,369,585 | `5ce02e05f7f5517501a0a70e2cc64b77f7c5a0a3b13e34570bbb33406c8be3af` | [download](https://raw.githubusercontent.com/emb-ai/rclicks/e20bf7636198545331a9d383b77e42107e97ea09/datasets/clicks.csv) |
| `inputs/coco_mval.zip` | 132,781,938 | `86829703329f28a11ebc93619bc5786752a8cdbd29f70bf5df264054d8f3712d` | [download](https://drive.usercontent.google.com/download?id=1oz1VT8YqykQFfx_Vtp_wtYFGz5mYBOnp&export=download&confirm=t) |
| `inputs/davis.zip` | 44,630,891 | `55c6062ba6e5ca375d632941f7ce7f789db4cd49543180a5fc9e8e8815421699` | [download](https://drive.usercontent.google.com/download?id=1DhwMOqbwH4tcIrVfqtSczdofjdHHnMCJ&export=download&confirm=t) |
| `inputs/grabcut.zip` | 11,453,763 | `15b031ac8ac02fa33da6be3155bba49e1e5e160918d57c134b800151d0a93b4d` | [download](https://drive.usercontent.google.com/download?id=1tU17eJaevYd5PQAwzEK6oG1N9eBJORC4&export=download&confirm=t) |
| `weights/coco_lvis_h18_itermask.pth` | 40,700,707 | `5f69cfce354d1507e3850bfc39ee7057c8dd27b6a4910d1d2dc724916b9ee32b` | [download](https://github.com/hkchengrex/Cutie/releases/download/v1.0/coco_lvis_h18_itermask.pth) |
| `weights/cocolvis_vit_base.pth` | 392,181,717 | `4c8472e21cdfed6d05301f14f5c6a244f21b453a59a8aee52238dc7b12223f4a` | [download](https://drive.usercontent.google.com/download?id=1Ouy_Oq_L_pEiGfMqF9LbzYVb70H13-TB&export=download&confirm=t) |
| `weights/sam2-small/config.json` | 5,698 | `97ff9f65b76d107acda4247885f0a5555d0048850ae3c5f97183df289aaecde9` | [download](https://huggingface.co/facebook/sam2.1-hiera-small/resolve/ee5bba1d82bb8749febdf90f45e84b687142ba03/config.json) |
| `weights/sam2-small/model.safetensors` | 184,305,280 | `0a4067b11ce1e23d5229203f11c718a823060d15a4b23fa2372a7d4b77cbbc60` | [download](https://huggingface.co/facebook/sam2.1-hiera-small/resolve/ee5bba1d82bb8749febdf90f45e84b687142ba03/model.safetensors) |
| `weights/sam2-small/preprocessor_config.json` | 683 | `6ebf229ee259368ce4a8d4f2fe893a72b053023710853e257253939e601f583d` | [download](https://huggingface.co/facebook/sam2.1-hiera-small/resolve/ee5bba1d82bb8749febdf90f45e84b687142ba03/preprocessor_config.json) |
| `weights/sam2-tiny/config.json` | 5,695 | `860aff9751b139d83a4ad7df1e5535416fded533e0ead02625edbefcb9953cce` | [download](https://huggingface.co/facebook/sam2.1-hiera-tiny/resolve/de431c4043854a71d8101e17995dfe596bf101a5/config.json) |
| `weights/sam2-tiny/model.safetensors` | 155,908,064 | `48c14467e5cf9e51870511feb72c89688e82dd74523142c0538b663e193ac2a7` | [download](https://huggingface.co/facebook/sam2.1-hiera-tiny/resolve/de431c4043854a71d8101e17995dfe596bf101a5/model.safetensors) |
| `weights/sam2-tiny/preprocessor_config.json` | 683 | `6ebf229ee259368ce4a8d4f2fe893a72b053023710853e257253939e601f583d` | [download](https://huggingface.co/facebook/sam2.1-hiera-tiny/resolve/de431c4043854a71d8101e17995dfe596bf101a5/preprocessor_config.json) |

### Pinned source archives and alternate click-table retrieval

| Item | Bytes | SHA-256 (matched) | Upstream location |
|---|---:|---|---|
| RClicks direct raw CSV | 60,369,585 | `5ce02e05f7f5517501a0a70e2cc64b77f7c5a0a3b13e34570bbb33406c8be3af` | [download](https://raw.githubusercontent.com/emb-ai/rclicks/e20bf7636198545331a9d383b77e42107e97ea09/datasets/clicks.csv) |
| RITM source archive | 6,088,552 | `c33e7383f83e38ef02a3f771ee387cecf92d34f99f750c7ccdbaef87ac802df5` | [download](https://codeload.github.com/supervisely-ecosystem/ritm-interactive-segmentation/tar.gz/15f772053c09c797bfa70756ed121aa536f147fa) |
| SimpleClick source archive | 2,521,464 | `a95efb0f71553d10ad8583b6798d7d16e729dc8ca57cb4fc7e816fe6f4da2a2d` | [download](https://codeload.github.com/uncbiag/SimpleClick/tar.gz/2f4efd2d9800732b7d509ac4343756e628bc91fe) |

The historical RITM original release endpoint returned HTTP 404; the Cutie release mirror already used in the frozen recipe was reachable and its complete checkpoint matched the expected digest. The recorded click table was independently recovered from its pinned Git object as well as directly downloaded (both 60,369,585 bytes and matching SHA-256). If the raw URL is unavailable, researchers can recover the exact file from the public official repository:

```bash
git clone --filter=blob:none --no-checkout https://github.com/emb-ai/rclicks.git
git -C rclicks show e20bf7636198545331a9d383b77e42107e97ea09:datasets/clicks.csv > clicks.csv
sha256sum clicks.csv
```

## Access and licensing scope

- The [RClicks official README](https://github.com/emb-ai/rclicks) lists the exact four Google Drive dataset IDs above. Its [NeurIPS 2024 paper, Appendix A and Q48–49](https://proceedings.neurips.cc/paper_files/paper/2024/file/e6b5bcc872666d37c469e5c5ba723669-Paper-Datasets_and_Benchmarks_Track.pdf) identifies the recorded clicks as CC BY-NC 4.0 and the evaluation software as MIT. The benchmark copies derive from upstream assets; this does not confer blanket redistribution rights on images or annotations.
- [COCO terms](https://cocodataset.org/dataset/termsofuse.htm): annotation and photographic rights are distinct. [DAVIS downloads](https://davischallenge.org/davis2017/code.html) and [Berkeley benchmark terms](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/bsds/) identify original data sources and academic terms. Exact GrabCut image redistribution rights were not independently established; use the upstream distribution and applicable terms, do not republish the files.
- The [SAM 2.1 Tiny](https://huggingface.co/facebook/sam2.1-hiera-tiny) and [Small](https://huggingface.co/facebook/sam2.1-hiera-small) model cards state Apache-2.0. [SimpleClick](https://github.com/uncbiag/SimpleClick) and [RITM](https://github.com/supervisely-ecosystem/ritm-interactive-segmentation) identify their code licenses and weight sources; do not infer universal rights to redistribute every training or model asset from a code license.
- The project code, principal measured panel, numerical references and plots are published directly here. For data rights and complete restoration instructions, see [asset provenance](github/data_manifests/ASSET_PROVENANCE.md), [restoration script](github/scripts/restore_public.sh), and [replay README](github/README.md). Raw third-party imagery, annotations, coordinates, stored binary masks, weights, auxiliary historical input arrays and private logs are not redistributed. Where permission allows, request access to private audit records from the corresponding author.
- This verification establishes anonymous byte-level access to every pinned input of the main experiment as of the stated date, not perpetual availability, third-party rights clearance for every image, a third-party independent model run, or full independent access to auxiliary historical/TETRIS assets. The principal numerical replay does not depend on obtaining the external assets.
