# CliffWalking-v1 – Reinforcement Learning

Φοιτητική εργασία Reinforcement Learning στο περιβάλλον **CliffWalking-v1 (Gymnasium)**.

Η εργασία υλοποιήθηκε στο πλαίσιο του μαθήματος **Ειδικά Θέματα Συστημάτων Αυτομάτου Ελέγχου** και περιλαμβάνει εκπαίδευση, αξιολόγηση και οπτικοποίηση πρακτόρων Reinforcement Learning.

---

## Περιγραφή

Στόχος της εργασίας είναι η εκπαίδευση ενός πράκτορα ώστε να μάθει τη βέλτιστη διαδρομή από την αρχική θέση προς το Goal, αποφεύγοντας τον γκρεμό (cliff) και ελαχιστοποιώντας το συνολικό κόστος.

Χρησιμοποιήθηκαν οι παρακάτω αλγόριθμοι:

* **DQN (Deep Q-Network)**
* **PPO (Proximal Policy Optimization)**

---

## Δομή Project

```
Project_Cliff_Walking/
├─ train_agent.py
├─ visualize_agent.py
├─ evaluate_agent.py
├─ requirements.txt
├─ REPORT.md
├─ models/
├─ RESULTS/
└─ training_logs/
```

---

## Εγκατάσταση

Απαιτείται Python 3.9+.

```bash
pip install -r requirements.txt
```

---

## Εκπαίδευση Πράκτορα (DQN)

Για την εκπαίδευση του πράκτορα με DQN:

```bash
python train_agent.py
```

Το εκπαιδευμένο μοντέλο αποθηκεύεται στον φάκελο:

```
models/dqn_cliff_final.zip
```

---

## Οπτικοποίηση Πράκτορα

Για την οπτικοποίηση της συμπεριφοράς του εκπαιδευμένου πράκτορα:

```bash
python visualize_agent.py
```

---

## Αξιολόγηση (Evaluation Metrics)

Για την ποσοτική αξιολόγηση των μοντέλων:

```bash
python evaluate_agent.py
```

Τα αποτελέσματα αποθηκεύονται στο αρχείο:

```
RESULTS/evaluation_metrics.txt
```

---

## TensorBoard

Για την προβολή των καμπυλών εκπαίδευσης:

```bash
tensorboard --logdir training_logs
```

---

## Αποτελέσματα

* Τα βασικά γραφήματα εκπαίδευσης βρίσκονται στον φάκελο `RESULTS/`.
* Η πλήρης ανάλυση και τα συμπεράσματα παρουσιάζονται στο αρχείο `REPORT.md`.