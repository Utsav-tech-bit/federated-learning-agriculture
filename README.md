# Federated Learning for Smart Agriculture Analytics
**SDG 2: Zero Hunger** | Node.js + Express backend, JavaScript dashboard

## 1. Abstract
Farms hold valuable data (soil nutrients, weather, crop history) but are reluctant to share it, and small farms alone have too little data for reliable models. This project uses **Federated Learning** so farms jointly train a crop-recommendation model **without sharing raw data**. Each farm is a separate client process; only model weight updates travel to the server.

## 2. Problem Statement
- Smallholder farmers lack data-driven crop advice, which limits yield and food security.
- Centralizing farm data raises privacy, ownership and trust concerns.
- Farm data is non-IID (different climates and crops), so single-farm models generalize poorly.

## 3. Link to SDG 2 (Zero Hunger)
| Target | Contribution |
|---|---|
| 2.3 Productivity of small-scale producers | Better crop choice for local soil and climate |
| 2.4 Sustainable food production | Less wasted fertilizer and water |
| 2.a Investment in agricultural technology | Privacy-preserving AI farms can adopt |

## 4. Architecture
```
 Farm client 1 ─┐                              ┌─ GET /api/model ──▶ clients
 Farm client 2 ─┼─ POST /api/update (weights) ─▶ Express server (FedAvg)
 ...            ┘   (no raw data)              └─ POST /api/predict ─▶ dashboard
```
| File | Role |
|---|---|
| `server.js` | Express coordinator: serves the global model, collects updates, runs FedAvg each round, evaluates on a held-out test set, exposes the predict API |
| `client/farm-client.js` | A farm node: keeps its data local, trains, uploads only weight deltas (optional DP noise) |
| `lib/model.js` | Softmax regression, SGD, FedAvg aggregation, clipping and noise, written from scratch |
| `lib/data.js` | Seeded synthetic data: 4 crops, 7 features, non-IID farms |
| `lib/federated.js` | Offline experiment comparing all approaches |
| `public/index.html` | Dashboard: live training chart, crop recommender, comparison |
| `scripts/` | `simulate.js` (offline results), `demo.js` (server + 8 farms) |

## 5. Method
1. Server starts with a zero model (round 1).
2. Each farm downloads the model, trains 3 local epochs on its private data, and uploads `delta = local - global`.
3. When all 8 farms have reported, the server sets `global += sum(n_i/N * delta_i)` (FedAvg), evaluates it, and starts the next round. 40 rounds in total.
4. **Privacy option:** each update is clipped and Gaussian noise is added (`DP_SIGMA=0.3`). This is DP-style protection, not a formal (epsilon, delta) guarantee.

## 6. How to Run
Requires Node.js 18+ (uses built-in `fetch`).
```bash
npm install
npm run simulate      # offline comparison, prints results
npm run demo          # server + 8 farm processes, then open http://localhost:3000
```
Manual mode, one terminal each:
```bash
npm start
node client/farm-client.js 1     # ... up to 8
DP_SIGMA=0.3 node client/farm-client.js 1   # with privacy noise
```
API: `GET /api/model`, `POST /api/update`, `GET /api/status`, `POST /api/predict` (`{"features":[N,P,K,temp,humidity,pH,rainfall]}`), `POST /api/simulate`, `POST /api/reset`.

## 7. Results (balanced test set, 1200 samples, synthetic data)
| Approach | Accuracy |
|---|---|
| Local-only (mean of 8 farms) | 91.8% |
| Local-only (worst farm) | 85.8% |
| **FedAvg** | **95.2%** |
| FedAvg + DP noise | 94.8% |
| Centralized (no privacy) | 95.4% |

- FedAvg comes within about 0.2 points of centralized training with no raw data shared.
- It improves on the average farm by about 3.4 points and on the weakest farm by about 9.4 points, so small or unusual farms gain the most.
- DP noise costs about 0.4 points here.
- The full multi-process run over HTTP ended at about 95.1%.

## 8. Limitations and Future Work
- Data is synthetic. Validate with real datasets (for example the Kaggle Crop Recommendation data).
- Linear model only. Try neural networks, yield prediction, disease detection from images.
- Add formal DP accounting, secure aggregation, authentication and TLS, and a database (MongoDB or PostgreSQL) for model versions and audit logs.
- Handle client dropout, asynchronous updates, personalization (FedProx, per-farm fine-tuning), and a mobile or IoT front end.

## 9. Conclusion
Federated learning lets farms collaborate on AI without surrendering their data. It gives every participant a better model than they could build alone and supports SDG 2 by helping produce more food with fewer resources.

## 10. References
- McMahan et al., *Communication-Efficient Learning of Deep Networks from Decentralized Data*, 2017.
- Dwork & Roth, *The Algorithmic Foundations of Differential Privacy*, 2014.
- UN SDG 2: https://sdgs.un.org/goals/goal2
