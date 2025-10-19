import pandas as pd
import numpy as np
import wittgenstein as lw
import pickle
import time
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from concurrent.futures import ProcessPoolExecutor

df_full = pd.read_csv('../data/combined.csv')
df_full = df_full.astype(str)

df_sample = df_full.copy()

df_sample = df_sample.sample(frac=1, random_state=42).reset_index(drop=True)


subset_indices = []
class_counts = df_sample['class'].value_counts()
for cls in class_counts.index:
    cls_indices = df_sample[df_sample['class'] == cls].index.tolist()
    cls_split = np.array_split(cls_indices, 7)
    if not subset_indices:
        subset_indices = cls_split
    else:
        for i in range(7):
            subset_indices[i] = np.concatenate((subset_indices[i], cls_split[i]))

def train_ripper_on_subset(indexes, subset_id):
    try:
        subset_df = df_sample.loc[indexes].copy()
        train_df, test_df = train_test_split(
            subset_df, test_size=0.3, random_state=38, stratify=subset_df['class']
        )

        model = lw.RIPPER(
            random_state=38 + subset_id, verbosity=1, k=2,
            prune_size=0.3, max_rules=25, max_rule_conds=7,
        )
        model.fit(train_df, class_feat='class', pos_class='p')

        y_pred = model.predict(test_df.drop(columns='class'))
        y_pred_str = ['p' if pred else 'e' for pred in y_pred]

        acc = accuracy_score(test_df['class'], y_pred_str)
        report = classification_report(test_df['class'], y_pred_str, output_dict=True)

        # Rule extraction: attempt rules() -> out_pretty() -> fallback to manual format
        try:
            rules_output = model.rules()
            if not rules_output or not isinstance(rules_output, str) or len(rules_output.strip()) == 0:
                raise ValueError("model.rules() returned empty")
        except Exception:
            try:
                rules_output = model.ruleset_.out_pretty()
                if not rules_output or not isinstance(rules_output, str):
                    raise ValueError("model.ruleset_.out_pretty() returned empty")
            except Exception:
                try:
                    rules_output = "\n".join([str(rule) for rule in model.ruleset_.rules])
                except Exception:
                    rules_output = "No rules extracted"

        # Final fallback in case anything above fails silently
        if not isinstance(rules_output, str):
            rules_output = str(rules_output)

        return {
            "subset_id": subset_id,
            "accuracy": acc,
            "report": report,
            "rules": rules_output,
            "y_test": list(test_df['class']),
            "y_pred": y_pred_str
        }
    except Exception as e:
        return {"subset_id": subset_id, "error": str(e)}

def main():
    start = time.time()
    results = []
    with ProcessPoolExecutor(max_workers=7) as executor:
        futures = [executor.submit(train_ripper_on_subset, indexes, idx)
                   for idx, indexes in enumerate(subset_indices)]
        for future in futures:
            results.append(future.result())

    for res in results:
        print(f"\n=== Subset {res['subset_id']} ===")
        if 'error' in res:
            print(f"Error: {res['error']}")
        else:
            print(f"Accuracy: {res['accuracy']:.4f}")
            print("Classification Report:")
            print(res['report'])
            print("Learned Rules:")
            print(res['rules'])
        print("\n---------------------------\n")

    with open("../data/ripper_results.pkl", "wb") as f:
        pickle.dump(results, f)

    print(f"\n Finished in {(time.time() - start)/60:.2f} minutes")

if __name__ == '__main__':
    main()