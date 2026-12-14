from pathlib import Path
from textwrap import dedent

import nbformat as nbf

root = Path(__file__).resolve().parent.parent
cells = []


def markdown(source):
    cells.append(nbf.v4.new_markdown_cell(dedent(source).strip()))


def code(source):
    cells.append(nbf.v4.new_code_cell(dedent(source).strip()))


markdown("""
    # When Does Dropout Help a CNN?
    ### Fashion-MNIST üzerinde bir karşılaştırma

    **Araştırma sorusu.** Dropout oranı ve konumu, küçük bir CNN'in test doğruluğunu ve
    eğitim–test doğruluk farkını nasıl değiştiriyor?

    Dropout'suz referansı, son evrişim bloğundan sonra veya Dense katmanından
    sonra uygulanan %20, %30 ve %50 dropout ile karşılaştırıyoruz. Her ayarı
    aynı üç rastgele tohumla çalıştırıyoruz. Veri bölünmesi, modelin öğrenilebilir
    katmanları, başlangıç ağırlıkları (tohum başına), veri karıştırma ayarı ve
    eğitim bütçesi sabit.

    **Google Colab.** Bu dosyayı Colab'da açıp **Çalışma zamanı → Tümünü çalıştır**
    seçeneğini kullanabilirsiniz. GPU kullanmak eğitimi hızlandırabilir.
    Ekrana gelen sonuçlar ve grafikler ayrıca `dropout_results` klasörüne yazılır.

    [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) ·
    [TensorFlow/Keras eğitim ve değerlendirme](https://www.tensorflow.org/guide/keras/training_with_built_in_methods)
""")

code("""
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import tensorflow as tf
    from tensorflow import keras

    SEEDS = (17, 42, 91)
    EPOCHS = 12
    BATCH_SIZE = 256
    RATES = (0.2, 0.3, 0.5)
    POSITIONS = ("Conv sonrası", "Dense sonrası")
    BASELINE = "Dropout yok"
    SETTINGS = [(BASELINE, None, 0.0)] + [
        (f"{position} %{rate * 100:.0f}", position, rate)
        for position in POSITIONS
        for rate in RATES
    ]
    OUT = Path("dropout_results")
    OUT.mkdir(exist_ok=True)

    (images, labels), (test_images, test_labels) = keras.datasets.fashion_mnist.load_data()

    # Resmî eğitim setinden her sınıf için 600 doğrulama örneği ayır.
    split_rng = np.random.default_rng(2026)
    validation_mask = np.zeros(len(labels), dtype=bool)
    for category in range(10):
        category_indices = np.flatnonzero(labels == category)
        sampled_indices = split_rng.choice(category_indices, size=600, replace=False)
        validation_mask[sampled_indices] = True

    def normalize(values):
        return values[..., np.newaxis].astype(np.float32) / 255.0

    x_train, y_train = normalize(images[~validation_mask]), labels[~validation_mask]
    x_val, y_val = normalize(images[validation_mask]), labels[validation_mask]
    x_test, y_test = normalize(test_images), test_labels

    print(f"TensorFlow {tf.__version__} | {'GPU' if tf.config.list_physical_devices('GPU') else 'CPU'}")
    print(f"Eğitim: {len(x_train):,} | Doğrulama: {len(x_val):,} | Test: {len(x_test):,}")
    print(f"{len(SETTINGS)} ayar × {len(SEEDS)} tohum × {EPOCHS} epoch")
""")

markdown("""
    ## Model ve değerlendirme

    İki evrişim katmanından sonra bir havuzlama katmanı, 64 birimli Dense
    katmanı ve 10 sınıflı çıkış kullanıyoruz. Her deneyde en fazla bir Dropout
    katmanı var. Tüm modeller aynı sayıda epoch boyunca Adam ile eğitilir.
    Eğitim boyunca öğrenme eğrileri eğitim ve doğrulama verisinden çıkarılır.
    Test seti her çalıştırmanın sonundaki değerlendirme için ayrılmıştır.
    Genelleme farkı, dropout kapalıyken son modelin eğitim doğruluğu eksi test
    doğruluğudur ve yüzde puan olarak raporlanır.
""")

code("""
    def build_model(position, rate, seed):
        layers = keras.layers
        model = keras.Sequential([
            keras.Input(shape=(28, 28, 1)),
            layers.Conv2D(
                16, 3, strides=2, padding="same", activation="relu",
                kernel_initializer=keras.initializers.GlorotUniform(seed=seed),
            ),
            layers.Conv2D(
                32, 3, padding="same", activation="relu",
                kernel_initializer=keras.initializers.GlorotUniform(seed=seed + 1),
            ),
            layers.MaxPooling2D(),
        ])
        if position == "Conv sonrası":
            model.add(layers.Dropout(rate, seed=seed + 4))
        model.add(layers.Flatten())
        model.add(layers.Dense(
            64, activation="relu",
            kernel_initializer=keras.initializers.GlorotUniform(seed=seed + 2),
        ))
        if position == "Dense sonrası":
            model.add(layers.Dropout(rate, seed=seed + 4))
        model.add(layers.Dense(
            10,
            kernel_initializer=keras.initializers.GlorotUniform(seed=seed + 3),
        ))
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
            metrics=["accuracy"],
        )
        return model

    def make_dataset(images, labels, shuffle_seed=None):
        dataset = tf.data.Dataset.from_tensor_slices((images, labels))
        if shuffle_seed is not None:
            dataset = dataset.shuffle(len(labels), seed=shuffle_seed)
        return dataset.batch(BATCH_SIZE).prefetch(1)

    train_eval = make_dataset(x_train, y_train)
    validation = make_dataset(x_val, y_val)
    test = make_dataset(x_test, y_test)
    records = []
    histories = []

    for setting, position, rate in SETTINGS:
        for seed in SEEDS:
            keras.backend.clear_session()
            keras.utils.set_random_seed(seed)
            model = build_model(position, rate, seed)
            training = make_dataset(x_train, y_train, shuffle_seed=seed)
            history = model.fit(training, validation_data=validation, epochs=EPOCHS, verbose=0)

            train_accuracy = 100 * model.evaluate(train_eval, verbose=0, return_dict=True)["accuracy"]
            val_accuracy = 100 * history.history["val_accuracy"][-1]
            test_accuracy = 100 * model.evaluate(test, verbose=0, return_dict=True)["accuracy"]
            records.append({
                "ayar": setting,
                "oran": rate,
                "tohum": seed,
                "egitim": train_accuracy,
                "dogrulama": val_accuracy,
                "test": test_accuracy,
                "fark": train_accuracy - test_accuracy,
            })
            histories.append(pd.DataFrame(history.history).assign(
                ayar=setting, tohum=seed, epoch=np.arange(1, EPOCHS + 1),
            ))
            print(f"{len(records):2d}/{len(SETTINGS) * len(SEEDS)} | {setting} | "
                  f"Tohum {seed} | Eğitim %{train_accuracy:.2f} | Test %{test_accuracy:.2f}", flush=True)

    runs = pd.DataFrame(records)
    learning_curves = pd.concat(histories, ignore_index=True)
    runs.to_csv(OUT / "deneyler.csv", index=False)
    learning_curves.to_csv(OUT / "ogrenme_egrileri.csv", index=False)
""")

markdown("""
    ## Sonuç tablosu ve grafikler

    Doğruluklar yüzde, farklar yüzde puan cinsindendir. Standart sapma üç tohum
    arasındaki değişimi gösterir. Referansa göre değişimleri hesaplarken aynı
    tohumdan gelen sonuçları eşleştiriyoruz.
""")

code("""
    baseline_runs = runs.loc[runs["ayar"] == BASELINE].set_index("tohum")
    runs["test_degisim"] = runs["test"] - runs["tohum"].map(baseline_runs["test"])
    runs["fark_degisim"] = runs["fark"] - runs["tohum"].map(baseline_runs["fark"])

    summary = runs.groupby("ayar", sort=False).agg(
        egitim=("egitim", "mean"),
        dogrulama=("dogrulama", "mean"),
        test=("test", "mean"),
        test_std=("test", "std"),
        fark=("fark", "mean"),
        fark_std=("fark", "std"),
        test_degisim=("test_degisim", "mean"),
        fark_degisim=("fark_degisim", "mean"),
    )
    summary.to_csv(OUT / "ozet.csv")
    display(summary.round(2).rename(columns={
        "egitim": "Eğitim %",
        "dogrulama": "Doğrulama %",
        "test": "Test %",
        "test_std": "Test SS",
        "fark": "Eğitim−test",
        "fark_std": "Fark SS",
        "test_degisim": "Test değişimi",
        "fark_degisim": "Fark değişimi",
    }))

    # Grafik etiketleri İngilizce (sunumla uyumlu).
    LABELS = {BASELINE: "No dropout"} | {
        f"{position} %{rate * 100:.0f}":
            f"After {'conv' if position == 'Conv sonrası' else 'dense'} {rate * 100:.0f}%"
        for position in POSITIONS
        for rate in RATES
    }

    colors = plt.get_cmap("tab10").colors
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), layout="constrained")
    x = np.arange(len(summary))
    for ax, metric, title in zip(
        axes, ("test", "fark"), ("Test accuracy (%)", "Train−test gap (percentage points)"),
    ):
        for index, (setting, row) in enumerate(summary.iterrows()):
            ax.errorbar(
                index, row[metric], yerr=row[f"{metric}_std"], color=colors[index],
                fmt="o", capsize=4, markersize=6,
            )
        ax.axhline(summary.loc[BASELINE, metric], color="0.55", linestyle="--", linewidth=1)
        ax.set(title=title, xticks=x)
        ax.set_xticklabels([LABELS[setting] for setting in summary.index], rotation=33, ha="right")
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Mean of three seeds ± one standard deviation")
    fig.savefig(OUT / "performans.png", dpi=150)
    plt.close(fig)
    display(fig)

    mean_curves = learning_curves.groupby(["ayar", "epoch"], sort=False).mean(numeric_only=True)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), layout="constrained")
    for ax, metric, title in zip(
        axes.flat,
        ("accuracy", "val_accuracy", "loss", "val_loss"),
        ("Training accuracy (%)", "Validation accuracy (%)", "Training loss", "Validation loss"),
    ):
        for index, setting in enumerate(summary.index):
            values = mean_curves.loc[setting, metric]
            ax.plot(values.index, values * 100 if "accuracy" in metric else values,
                    color=colors[index], label=LABELS[setting])
        ax.set(title=title, xlabel="Epoch")
        ax.grid(alpha=0.25)
    axes[0, 0].legend(fontsize=8)
    fig.savefig(OUT / "ogrenme_egrileri.png", dpi=150)
    plt.close(fig)
    display(fig)
""")

markdown("""
    ## Yorum

    Modelleri doğrulama doğruluğuna göre karşılaştırıp test performanslarını
    referansla birlikte raporluyoruz. Genelleme farkını test doğruluğuyla birlikte
    okuyun. Eğitim–test farkının daralması, eğitim doğruluğu düşerken test başarısı
    geriliyorsa tek başına iyileşme sayılmaz. Eğitim ve doğrulama başarısındaki
    birlikte düşüş, kullanılan eğitim bütçesinde yetersiz öğrenmeye işaret edebilir.
    Üç tohumdan gelen küçük farkları kesin iyileşme olarak yorumlamıyoruz.
""")

code("""
    reference = summary.loc[BASELINE]
    dropout_summary = summary.drop(BASELINE)
    best = dropout_summary["dogrulama"].idxmax()
    selected = dropout_summary.loc[best]
    improved_both = dropout_summary[
        (dropout_summary["test_degisim"] > 0) & (dropout_summary["fark_degisim"] < 0)
    ]
    print(f"Dropout'suz CNN: ortalama test %{reference['test']:.2f}, "
          f"eğitim−test farkı {reference['fark']:.2f} yüzde puan.")
    print(f"Dropout seçenekleri içinde en yüksek doğrulama doğruluğu: {best} "
          f"(%{selected['dogrulama']:.2f}).")
    print(f"Bu ayar: ortalama test %{selected['test']:.2f} "
          f"({selected['test_degisim']:+.2f} yüzde puan), "
          f"eğitim−test farkı {selected['fark']:.2f} "
          f"({selected['fark_degisim']:+.2f} yüzde puan).")
    if improved_both.empty:
        print("Bu deneyde test doğruluğunu artırıp eğitim−test farkını aynı anda azaltan ayar gözlenmedi.")
    else:
        print("Test doğruluğunu artıran ve eğitim−test farkını azaltan ayarlar: "
              + ", ".join(improved_both.index))
""")

nb = nbf.v4.new_notebook(
    cells=cells,
    metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "colab": {"name": "Fashion_MNIST_Dropout.ipynb"},
    },
)
nbf.validate(nb)
for cell in nb.cells:
    if cell.cell_type == "code":
        compile(cell.source, "<notebook cell>", "exec")

nbf.write(nb, root / "outputs" / "Fashion_MNIST_Dropout.ipynb")
