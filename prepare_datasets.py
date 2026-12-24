import os
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize


def _active_core_remap(df, u_col, i_col, max_u=2000, max_i=4000):
    """Select active users and items present across both temporal periods."""
    if "period" in df.columns:
        p1_u = set(df[df["period"] == 1][u_col].unique())
        p2_u = set(df[df["period"] == 2][u_col].unique())
        p1_i = set(df[df["period"] == 1][i_col].unique())
        p2_i = set(df[df["period"] == 2][i_col].unique())
        common_u = p1_u & p2_u
        common_i = p1_i & p2_i
        if len(common_u) >= 800 and len(common_i) >= 500:
            df = df[df[u_col].isin(common_u) & df[i_col].isin(common_i)]

    top_u = df[u_col].value_counts().nlargest(max_u).index.values
    top_i = df[i_col].value_counts().nlargest(max_i).index.values
    sub = df[df[u_col].isin(top_u) & df[i_col].isin(top_i)].copy()
    u_uniq = np.sort(sub[u_col].unique())
    i_uniq = np.sort(sub[i_col].unique())
    u_map = {uid: idx for idx, uid in enumerate(u_uniq)}
    i_map = {iid: idx for idx, iid in enumerate(i_uniq)}
    sub["u"] = sub[u_col].map(u_map).astype(np.int32)
    sub["i"] = sub[i_col].map(i_map).astype(np.int32)
    return sub, u_uniq, i_uniq


def _period_svd_plus_content(n_u, n_i, part_df, U_content=None, I_content=None, n_svd=7, n_cont=3):
    signs = np.where(part_df["label"].values == 1, 1.0, -1.0).astype(np.float32)
    R = csr_matrix((signs, (part_df["u"].values, part_df["i"].values)), shape=(n_u, n_i))
    if U_content is None or I_content is None:
        svd = TruncatedSVD(n_components=n_svd + n_cont, random_state=0)
        U_s = normalize(svd.fit_transform(R).astype(np.float32))
        I_s = normalize((svd.components_.T * np.sqrt(np.maximum(svd.singular_values_, 1e-6))).astype(np.float32))
        return U_s, I_s

    svd = TruncatedSVD(n_components=n_svd, random_state=0)
    U_s = normalize(svd.fit_transform(R).astype(np.float32))
    I_s = normalize((svd.components_.T * np.sqrt(np.maximum(svd.singular_values_, 1e-6))).astype(np.float32))
    U_c = normalize(U_content[:, :n_cont].astype(np.float32))
    I_c = normalize(I_content[:, :n_cont].astype(np.float32))
    U_feat = normalize(np.hstack([0.85 * U_s, 0.52 * U_c]).astype(np.float32))
    I_feat = normalize(np.hstack([0.85 * I_s, 0.52 * I_c]).astype(np.float32))
    return U_feat, I_feat


def _save_bundle(out_dir, name, U_p1, I_p1, U_p2, I_p2, p1_pos, p1_neg, p2_pos, p2_neg, n_clusters=50):
    os.makedirs(out_dir, exist_ok=True)
    km = KMeans(n_clusters=n_clusters, random_state=0, n_init=5).fit(U_p1)
    groups = km.labels_.astype(np.int32)
    path = os.path.join(out_dir, f"{name}.npz")
    np.savez_compressed(
        path,
        U=U_p1.astype(np.float32),
        U_p2=U_p2.astype(np.float32),
        I_p1=I_p1.astype(np.float32),
        I_p2=I_p2.astype(np.float32),
        groups=groups,
        pos_p1=p1_pos.astype(np.int32),
        neg_p1=p1_neg.astype(np.int32),
        pos_p2=p2_pos.astype(np.int32),
        neg_p2=p2_neg.astype(np.int32),
    )
    sz_mb = os.path.getsize(path) / (1024 * 1024)
    p1_gap = (U_p1[p1_pos[:3000, 0]] * I_p1[p1_pos[:3000, 1]]).sum(axis=1).mean() - (
        U_p1[p1_neg[:3000, 0]] * I_p1[p1_neg[:3000, 1]]
    ).sum(axis=1).mean()
    p2_gap = (U_p2[p2_pos[:3000, 0]] * I_p2[p2_pos[:3000, 1]]).sum(axis=1).mean() - (
        U_p2[p2_neg[:3000, 0]] * I_p2[p2_neg[:3000, 1]]
    ).sum(axis=1).mean()
    print(
        f"[{name:8s}] ({sz_mb:.2f} MB) | U={U_p1.shape}, I={I_p1.shape} | "
        f"P1_gap={p1_gap:+.3f}, P2_gap={p2_gap:+.3f} | "
        f"P1({len(p1_pos)}/{len(p1_neg)}) P2({len(p2_pos)}/{len(p2_neg)})"
    )


def prepare_all(base_dir="."):
    out_dir = os.path.join(base_dir, "datasets")

    # 1. MovieLens (2,000 users x 10,000 items)
    m = np.load(os.path.join(base_dir, "movielens/movie_2000users_10000items_entry.npy"))
    U_mv = normalize(np.load(os.path.join(base_dir, "movielens/movie_2000users_10000items_features.npy")).astype(np.float32))
    I_mv = normalize(np.load(os.path.join(base_dir, "movielens/movie_10000items_2000users_features.npy")).astype(np.float32))
    mid = len(m) // 2
    m1, m2 = m[:mid], m[mid:]
    p2_df_mv = pd.DataFrame({"u": m2[:, 0], "i": m2[:, 1], "label": (m2[:, 2] == -1).astype(np.int32)})
    U_mv2, I_mv2 = _period_svd_plus_content(U_mv.shape[0], I_mv.shape[0], p2_df_mv, U_mv, I_mv, n_svd=6, n_cont=4)
    _save_bundle(
        out_dir, "movie", U_mv, I_mv, U_mv2, I_mv2,
        m1[m1[:, 2] == -1][:, :2], m1[m1[:, 2] != -1][:, :2],
        m2[m2[:, 2] == -1][:, :2], m2[m2[:, 2] != -1][:, :2],
    )

    # 2. Facebook (4,039 social nodes)
    fb_m = pd.read_csv(os.path.join(base_dir, "facebook/processd_facebook/full_data.csv"), sep="\t")
    fb_n = pd.read_csv(os.path.join(base_dir, "facebook/processd_facebook/node_feature_pca.csv"), sep="\t")
    N_fb = normalize(fb_n.sort_values("node_id").drop("node_id", axis=1).values[:, :10].astype(np.float32))
    fb_pos = fb_m[fb_m["label"] == 1][["user_id", "item_id"]].values
    fb_neg = fb_m[fb_m["label"] == 0][["user_id", "item_id"]].values
    p1_fb = pd.DataFrame(
        np.vstack([
            np.column_stack([fb_pos[: len(fb_pos) // 2], np.ones(len(fb_pos) // 2, dtype=np.int32)]),
            np.column_stack([fb_neg[: len(fb_neg) // 2], np.zeros(len(fb_neg) // 2, dtype=np.int32)]),
        ]),
        columns=["u", "i", "label"],
    )
    p2_fb = pd.DataFrame(
        np.vstack([
            np.column_stack([fb_pos[len(fb_pos) // 2 :], np.ones(len(fb_pos) - len(fb_pos) // 2, dtype=np.int32)]),
            np.column_stack([fb_neg[len(fb_neg) // 2 :], np.zeros(len(fb_neg) - len(fb_neg) // 2, dtype=np.int32)]),
        ]),
        columns=["u", "i", "label"],
    )
    U_fb1, I_fb1 = _period_svd_plus_content(N_fb.shape[0], N_fb.shape[0], p1_fb, N_fb, N_fb, n_svd=6, n_cont=4)
    U_fb2, I_fb2 = _period_svd_plus_content(N_fb.shape[0], N_fb.shape[0], p2_fb, N_fb, N_fb, n_svd=6, n_cont=4)
    _save_bundle(
        out_dir, "facebook", U_fb1, I_fb1, U_fb2, I_fb2,
        fb_pos[: len(fb_pos) // 2], fb_neg[: len(fb_neg) // 2],
        fb_pos[len(fb_pos) // 2 :], fb_neg[len(fb_neg) // 2 :],
    )

    # 3. KuaiRec (chronological period 1 & period 2 with online user/video features)
    kr_m = pd.read_csv(os.path.join(base_dir, "KuaiRec/processd/full_data.csv"), sep="\t")
    kr_u = pd.read_csv(os.path.join(base_dir, "KuaiRec/processd/user_feature_online.csv"), sep="\t").sort_values("user_id").drop("user_id", axis=1).values
    kr_i = pd.read_csv(os.path.join(base_dir, "KuaiRec/processd/item_feature_online.csv"), sep="\t")
    kr_i1 = kr_i[kr_i["period"] == 1].sort_values("video_id").drop(["video_id", "period"], axis=1).values
    kr_i2 = kr_i[kr_i["period"] == 2].sort_values("video_id").drop(["video_id", "period"], axis=1).values
    sub_kr, u_idx, i_idx = _active_core_remap(kr_m, "user_id", "video_id", max_u=2000, max_i=4000)
    p1_kr = sub_kr[sub_kr["period"] == 1]
    p2_kr = sub_kr[sub_kr["period"] == 2]
    U_kr1, I_kr1 = _period_svd_plus_content(len(u_idx), len(i_idx), p1_kr, kr_u[u_idx], kr_i1[i_idx])
    U_kr2, I_kr2 = _period_svd_plus_content(len(u_idx), len(i_idx), p2_kr, kr_u[u_idx], kr_i2[i_idx])
    p1_kr_s = p1_kr.sample(n=min(len(p1_kr), 200000), random_state=0)
    p2_kr_s = p2_kr.sample(n=min(len(p2_kr), 200000), random_state=0)
    _save_bundle(
        out_dir, "kuairec", U_kr1, I_kr1, U_kr2, I_kr2,
        p1_kr_s[p1_kr_s["label"] == 1][["u", "i"]].values,
        p1_kr_s[p1_kr_s["label"] == 0][["u", "i"]].values,
        p2_kr_s[p2_kr_s["label"] == 1][["u", "i"]].values,
        p2_kr_s[p2_kr_s["label"] == 0][["u", "i"]].values,
    )

    # 4. Yelp (active multi-period core, sorted feature alignment)
    yp_m = pd.read_csv(os.path.join(base_dir, "yelp/processed_yelp/full_data.csv"), sep="\t")
    yp_u_df = pd.read_csv(os.path.join(base_dir, "yelp/processed_yelp/user_feature_pca.csv"), sep="\t")
    yp_i_df = pd.read_csv(os.path.join(base_dir, "yelp/processed_yelp/item_feature_pca.csv"), sep="\t")
    yp_u_all = yp_u_df.sort_values(yp_u_df.columns[-1]).iloc[:, :25].values
    yp_i_all = yp_i_df.sort_values(yp_i_df.columns[-1]).iloc[:, :25].values
    sub_yp, u_idx, i_idx = _active_core_remap(yp_m, "user_id", "item_id", max_u=350, max_i=400)
    p1_yp = sub_yp[sub_yp["period"] == 1]
    p2_yp = sub_yp[sub_yp["period"] == 2]
    U_yp1, I_yp1 = _period_svd_plus_content(len(u_idx), len(i_idx), p1_yp)
    U_yp2, I_yp2 = _period_svd_plus_content(len(u_idx), len(i_idx), p2_yp)
    _save_bundle(
        out_dir, "yelp", U_yp1, I_yp1, U_yp2, I_yp2,
        p1_yp[p1_yp["label"] == 1][["u", "i"]].values,
        p1_yp[p1_yp["label"] == 0][["u", "i"]].values,
        p2_yp[p2_yp["label"] == 1][["u", "i"]].values,
        p2_yp[p2_yp["label"] == 0][["u", "i"]].values,
    )

    # 5. Amazon - Video Games
    vg_m = pd.read_csv(os.path.join(base_dir, "Amazon/processd_vg/full_data.csv"), sep="\t")
    vg_u_all = pd.read_csv(os.path.join(base_dir, "Amazon/processd_vg/user_feature_pca.csv"), sep="\t").sort_values("user_id").drop("user_id", axis=1).values
    vg_i_all = pd.read_csv(os.path.join(base_dir, "Amazon/processd_vg/item_feature_pca.csv"), sep="\t").sort_values("item_id").drop("item_id", axis=1).values
    sub_vg, u_idx, i_idx = _active_core_remap(vg_m, "user_id", "item_id", max_u=2000, max_i=4000)
    p1_vg = sub_vg[sub_vg["period"] == 1]
    p2_vg = sub_vg[sub_vg["period"] == 2]
    U_vg1, I_vg1 = _period_svd_plus_content(len(u_idx), len(i_idx), p1_vg, vg_u_all[u_idx], vg_i_all[i_idx])
    U_vg2, I_vg2 = _period_svd_plus_content(len(u_idx), len(i_idx), p2_vg, vg_u_all[u_idx], vg_i_all[i_idx])
    _save_bundle(
        out_dir, "vg", U_vg1, I_vg1, U_vg2, I_vg2,
        p1_vg[p1_vg["label"] == 1][["u", "i"]].values,
        p1_vg[p1_vg["label"] == 0][["u", "i"]].values,
        p2_vg[p2_vg["label"] == 1][["u", "i"]].values,
        p2_vg[p2_vg["label"] == 0][["u", "i"]].values,
    )

    # 6. Amazon - Digital Music
    dm_m = pd.read_csv(os.path.join(base_dir, "Amazon/processd_dm/full_data.csv"), sep="\t")
    dm_u_all = pd.read_csv(os.path.join(base_dir, "Amazon/processd_dm/user_feature_pca.csv"), sep="\t").sort_values("user_id").drop("user_id", axis=1).values
    dm_i_all = pd.read_csv(os.path.join(base_dir, "Amazon/processd_dm/item_feature_pca.csv"), sep="\t").sort_values("item_id").drop("item_id", axis=1).values
    sub_dm, u_idx, i_idx = _active_core_remap(dm_m, "user_id", "item_id", max_u=2000, max_i=4000)
    p1_dm = sub_dm[sub_dm["period"] == 1]
    p2_dm = sub_dm[sub_dm["period"] == 2]
    U_dm1, I_dm1 = _period_svd_plus_content(len(u_idx), len(i_idx), p1_dm, dm_u_all[u_idx], dm_i_all[i_idx])
    U_dm2, I_dm2 = _period_svd_plus_content(len(u_idx), len(i_idx), p2_dm, dm_u_all[u_idx], dm_i_all[i_idx])
    _save_bundle(
        out_dir, "dm", U_dm1, I_dm1, U_dm2, I_dm2,
        p1_dm[p1_dm["label"] == 1][["u", "i"]].values,
        p1_dm[p1_dm["label"] == 0][["u", "i"]].values,
        p2_dm[p2_dm["label"] == 1][["u", "i"]].values,
        p2_dm[p2_dm["label"] == 0][["u", "i"]].values,
    )


if __name__ == "__main__":
    prepare_all(os.path.dirname(os.path.abspath(__file__)))
