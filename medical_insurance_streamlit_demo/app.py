from pathlib import Path
import streamlit as st
import pandas as pd
import joblib
import json
import matplotlib.pyplot as plt

try:
    import shap
    SHAP_AVAILABLE = True
except Exception:
    SHAP_AVAILABLE = False

# 1. 页面设置

st.set_page_config(
    page_title="医疗保险费用预测与风险分层系统",
    page_icon="🏥",
    layout="wide"
)

BASE_DIR = Path(__file__).parent

# 2. 读取模型、风险阈值、特征列

@st.cache_resource
def load_model():
    return joblib.load(BASE_DIR / "best_lgbm_model.pkl")


@st.cache_data
def load_config():
    with open(BASE_DIR / "risk_thresholds.json", "r", encoding="utf-8") as f:
        thresholds = json.load(f)

    with open(BASE_DIR / "feature_columns.json", "r", encoding="utf-8") as f:
        feature_columns = json.load(f)

    return thresholds, feature_columns


model = load_model()
thresholds, feature_columns = load_config()

@st.cache_resource
def load_shap_explainer(_model):
    if SHAP_AVAILABLE:
        return shap.TreeExplainer(_model)
    return None

explainer = load_shap_explainer(model)

low_threshold = thresholds["low_threshold"]
high_threshold = thresholds["high_threshold"]

# 原始数据 charges 的平均值
AVG_COST = 13270.42


# 3. 工具函数

def assign_risk_level(pred_charge):
    if pred_charge <= low_threshold:
        return "低风险"
    elif pred_charge <= high_threshold:
        return "中风险"
    else:
        return "高风险"


def risk_level_explain(risk_level):
    if risk_level == "低风险":
        return "预测费用低于样本预测费用的中位数，当前费用风险相对较低。"
    elif risk_level == "中风险":
        return "预测费用位于样本预测费用的50%—80%分位区间，属于中等风险水平。"
    else:
        return "预测费用高于样本预测费用的80%分位数，属于需要重点关注的高费用风险人群。"


def build_input_dataframe(age, sex, bmi, children, smoker, region):
    input_data = pd.DataFrame({
        "age": [age],
        "bmi": [bmi],
        "children": [children],
        "sex_male": [1 if sex == "male" else 0],
        "smoker_yes": [1 if smoker == "yes" else 0],
        "region_northwest": [1 if region == "northwest" else 0],
        "region_southeast": [1 if region == "southeast" else 0],
        "region_southwest": [1 if region == "southwest" else 0]
    })

    input_data = input_data[feature_columns]
    return input_data

def make_risk_reasons(age, bmi, children, smoker, region):
    reasons = []

    if smoker == "yes":
        reasons.append({
            "title": "🚬 吸烟状态｜高影响",
            "text": "该用户为吸烟者。结合模型解释结果，吸烟通常是推高医疗保险费用预测的最重要因素之一。"
        })
    else:
        reasons.append({
            "title": "🚬 吸烟状态｜低影响",
            "text": "该用户为非吸烟者，未表现出吸烟相关的高费用风险特征。"
        })

    if bmi >= 30:
        reasons.append({
            "title": "⚖️ BMI偏高｜中高影响",
            "text": f"该用户 BMI 为 {bmi:.2f}，超过一般健康区间，可能增加慢性病和高额医疗支出的风险。"
        })
    elif bmi >= 25:
        reasons.append({
            "title": "⚖️ BMI略高｜中等影响",
            "text": f"该用户 BMI 为 {bmi:.2f}，处于偏高水平，对医疗费用预测有一定影响。"
        })
    else:
        reasons.append({
            "title": "⚖️ BMI水平｜低影响",
            "text": f"该用户 BMI 为 {bmi:.2f}，未表现出明显的高BMI风险特征。"
        })

    if age >= 50:
        reasons.append({
            "title": "🎂 年龄因素｜中高影响",
            "text": f"该用户年龄为 {age} 岁，年龄增长通常会提高医疗服务使用概率和医疗费用。"
        })
    elif age >= 40:
        reasons.append({
            "title": "🎂 年龄因素｜中等影响",
            "text": f"该用户年龄为 {age} 岁，年龄因素对费用预测有一定推动作用。"
        })
    else:
        reasons.append({
            "title": "🎂 年龄因素｜低影响",
            "text": f"该用户年龄为 {age} 岁，年龄风险相对较低。"
        })

    if children >= 3:
        reasons.append({
            "title": "👶 子女数量｜中等影响",
            "text": f"该用户子女数量为 {children}。children 是模型输入变量之一，会对费用预测产生一定影响，但整体重要性通常弱于吸烟、年龄和 BMI。"
        })
    elif children >= 1:
        reasons.append({
            "title": "👶 子女数量｜低到中等影响",
            "text": f"该用户子女数量为 {children}。该变量参与模型预测，但在当前模型解释结果中不是最主要的费用推动因素。"
        })
    else:
        reasons.append({
            "title": "👶 子女数量｜低影响",
            "text": "该用户子女数量为 0。该变量参与模型预测，但通常不是费用变化的主要来源。"
        })

    reasons.append({
        "title": "🌍 地区因素｜低到中等影响",
        "text": f"该用户所在地区为 {region}。地区变量会对预测结果产生一定修正，但整体影响通常弱于吸烟、年龄和 BMI。"
    })

    return reasons

# 4. 页面标题
st.title("🏥 医疗保险费用预测与参保人风险分层系统")

st.write(
    "输入个人健康与基本信息后，系统将预测医疗保险费用，并给出风险等级、风险因素解释和情景模拟结果。"
)

st.divider()


# 5. 侧边栏输入

st.sidebar.title("🧾 请输入参保人信息")

age = st.sidebar.number_input("年龄 age", min_value=18, max_value=100, value=40, step=1)
sex = st.sidebar.selectbox("性别 sex", ["female", "male"])
bmi = st.sidebar.number_input("BMI", min_value=10.0, max_value=60.0, value=24.69, step=0.1)
children = st.sidebar.number_input("子女数量 children", min_value=0, max_value=10, value=3, step=1)
smoker = st.sidebar.selectbox("是否吸烟 smoker", ["no", "yes"])
region = st.sidebar.selectbox("地区 region", ["northeast", "northwest", "southeast", "southwest"])

predict_button = st.sidebar.button("🚀 开始预测")

input_data = build_input_dataframe(age, sex, bmi, children, smoker, region)

# 6. 未预测时

if not predict_button:
    st.info("请在左侧输入信息后，点击“开始预测”。")

    st.subheader("📌 当前输入预览")
    st.dataframe(input_data, use_container_width=True)

    st.markdown(
        """
### 系统将输出：
- 预测医疗保险费用
- 低 / 中 / 高风险等级
- 与平均人群的费用对比
- 结构化风险因素解释
- What-if 情景模拟
- 模型输入特征展示
- 多模型预测效果对比
"""
    )


# 7. 预测后页面

else:
    pred_charge = model.predict(input_data)[0]
    risk_level = assign_risk_level(pred_charge)

    diff = pred_charge - AVG_COST
    diff_percent = diff / AVG_COST * 100

    # 顶部结果卡片
    st.subheader("📊 预测结果总览")

    result_col1, result_col2, result_col3 = st.columns(3)

    result_col1.metric("💰 预测医疗费用", f"${pred_charge:,.2f}")
    result_col2.metric("📌 风险等级", risk_level)

    if risk_level == "低风险":
        result_col3.metric("风险提示", "费用风险较低")
        st.success("🟢 " + risk_level_explain(risk_level))
    elif risk_level == "中风险":
        result_col3.metric("风险提示", "需适度关注")
        st.warning("🟡 " + risk_level_explain(risk_level))
    else:
        result_col3.metric("风险提示", "高费用风险人群")
        st.error("🔴 " + risk_level_explain(risk_level))

    st.divider()

    # 用 tabs 分区展示
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📋 风险分析报告",
        "📊 与平均人群对比",
        "🔁 What-if 情景模拟",
        "🧠 模型输入与解释",
        "📈 模型对比"
    ])

    # -------------------------
    # Tab 1：风险分析报告
    # -------------------------
    with tab1:
        st.subheader("📋 个体风险分析报告")

        profile_col1, profile_col2, profile_col3 = st.columns(3)

        profile_col1.write(f"**年龄：** {age} 岁")
        profile_col1.write(f"**性别：** {sex}")

        profile_col2.write(f"**BMI：** {bmi:.2f}")
        profile_col2.write(f"**子女数量：** {children}")

        profile_col3.write(f"**是否吸烟：** {smoker}")
        profile_col3.write(f"**地区：** {region}")

        st.markdown("### 主要风险因素")

        reasons = make_risk_reasons(age, bmi, children, smoker, region)

        for item in reasons:
            with st.expander(item["title"], expanded=True):
                st.write(item["text"])

        st.markdown("### 风险等级解释")

        if risk_level == "高风险":
            st.error(
                "该用户被划分为高风险，说明其预测医疗费用处于样本预测费用的前20%左右。"
                "在保险风险识别场景中，这类用户通常需要重点关注。"
            )
        elif risk_level == "中风险":
            st.warning(
                "该用户被划分为中风险，说明其预测费用处于中间偏高水平。"
                "相比低风险用户，其未来可能具有更高的费用支出风险。"
            )
        else:
            st.success(
                "该用户被划分为低风险，说明其预测费用相对较低。"
                "但该结果仅基于当前公开数据集和模型特征，不代表真实健康状态。"
            )

    # -------------------------
    # Tab 2：与平均人群对比
    # -------------------------
    with tab2:
        st.subheader("📊 与平均人群对比")

        compare_col1, compare_col2, compare_col3 = st.columns(3)

        compare_col1.metric("当前用户预测费用", f"${pred_charge:,.2f}")
        compare_col2.metric("样本平均费用", f"${AVG_COST:,.2f}")

        if diff >= 0:
            compare_col3.metric("高于平均水平", f"{diff_percent:.1f}%")
            st.write(
                f"该用户预测医疗费用比样本平均水平高约 **{diff_percent:.1f}%**，"
                f"高出约 **${diff:,.2f}**。"
            )
        else:
            compare_col3.metric("低于平均水平", f"{abs(diff_percent):.1f}%")
            st.write(
                f"该用户预测医疗费用比样本平均水平低约 **{abs(diff_percent):.1f}%**，"
                f"低出约 **${abs(diff):,.2f}**。"
            )

        st.markdown(
            """
这一模块用于把个体预测结果放回整体样本中比较。相比只输出一个费用数字，
这种对比更有助于理解该用户在整体参保人群中的相对风险位置。
"""
        )

    # -------------------------
    # Tab 3：What-if 模拟
    # -------------------------
    with tab3:
        st.subheader("🔁 What-if 情景模拟：如果吸烟状态改变")

        st.write(
            "What-if 模拟用于观察关键变量变化后，模型预测费用和风险等级可能如何变化。"
        )

        if smoker == "yes":
            input_no_smoke = input_data.copy()
            input_no_smoke["smoker_yes"] = 0

            pred_no_smoke = model.predict(input_no_smoke)[0]
            risk_no_smoke = assign_risk_level(pred_no_smoke)

            decrease = pred_charge - pred_no_smoke
            decrease_percent = decrease / pred_charge * 100

            what_col1, what_col2, what_col3 = st.columns(3)

            what_col1.metric("当前预测费用", f"${pred_charge:,.2f}")
            what_col2.metric("假设不吸烟后的预测费用", f"${pred_no_smoke:,.2f}")
            what_col3.metric("费用下降比例", f"{decrease_percent:.1f}%")

            st.write(
                f"如果将该用户的吸烟状态从 **yes** 调整为 **no**，"
                f"模型预测费用将下降约 **${decrease:,.2f}**，"
                f"风险等级可能由 **{risk_level}** 变化为 **{risk_no_smoke}**。"
            )
        else:
            st.success("该用户当前为非吸烟者，因此不进行戒烟情景模拟。")

        st.caption(
            "说明：What-if 模拟不是医学建议，而是基于当前模型的辅助分析，用于展示关键变量变化对预测结果的影响。"
        )

    # -------------------------
    # Tab 4：模型输入与解释
    # -------------------------
    with tab4:
        st.subheader("🧠 模型输入与解释")

        st.markdown(
            """
本系统使用 LightGBM 作为最终预测模型。结合前期 SHAP 分析结果，
影响医疗费用预测的主要因素通常包括：

1. 是否吸烟 smoker_yes  
2. 年龄 age  
3. BMI  
4. 子女数量 children  
5. 性别与地区变量  

其中，吸烟状态通常是推动预测费用上升的最主要因素。
"""
        )

        st.markdown("### 当前模型输入特征")

        st.dataframe(
            input_data.T.rename(columns={0: "当前用户取值"}),
            use_container_width=True
        )

        st.caption(
            "说明：模型输入已经完成了类别变量编码，例如 smoker_yes=1 表示吸烟，sex_male=1 表示男性。"
        )

        st.markdown("### SHAP Waterfall 单样本解释图")

        st.write(
            f"当前解释对象：{age}岁，BMI={bmi:.2f}，吸烟={smoker}，地区={region}，"
            f"预测费用=${pred_charge:,.2f}，风险等级={risk_level}。"
        )

        if not SHAP_AVAILABLE:
            st.warning(
                "当前环境没有安装 shap，暂时无法显示 waterfall 图。"
                "请在终端运行：python -m pip install shap matplotlib"
            )
        elif explainer is None:
            st.warning("SHAP 解释器未成功加载，暂时无法显示 waterfall 图。")
        else:
            try:
                plt.close("all")

                shap_values_single = explainer(input_data)

                shap.plots.waterfall(
                    shap_values_single[0],
                    max_display=8,
                    show=False
                )

                fig = plt.gcf()
                fig.set_size_inches(9, 5)

                st.pyplot(fig, clear_figure=True)
                plt.close(fig)

                st.caption(
                    "图中红色表示该特征推高预测费用，蓝色表示该特征拉低预测费用。"
                    "waterfall 图展示了模型如何从平均预测值逐步得到当前用户的预测费用。"
                )

            except Exception as e:
                st.warning("SHAP waterfall 图暂时无法显示。")
                st.write(e)
    # -------------------------
    # Tab 5：模型对比
    # -------------------------
    with tab5:
        st.subheader("📈 模型对比面板")

        st.markdown(
            """
本模块展示不同机器学习模型在测试集上的预测效果。评价指标包括：

- **R²**：越高越好，表示模型对医疗费用变化的解释能力越强。
- **MAE**：越低越好，表示平均预测误差越小。
- **RMSE**：越低越好，对较大的预测误差更敏感。
"""
        )

        model_compare_final = pd.DataFrame({
            "模型": [
                "Linear Regression",
                "Random Forest",
                "XGBoost",
                "LightGBM",
                "LightGBM + log"
            ],
            "R²": [
                0.749781,
                0.825458,
                0.854422,
                0.863617,
                0.854859
            ],
            "MAE": [
                3924.636038,
                2669.171577,
                2446.459844,
                2326.049904,
                2039.658386
            ],
            "RMSE": [
                5689.308291,
                4751.712304,
                4339.580852,
                4200.298097,
                4333.059005
            ]
        })

        st.markdown("### 1. 模型指标对比表")

        st.dataframe(
            model_compare_final,
            use_container_width=True
        )

        st.markdown("### 2. 关键指标可视化")

        chart_df = model_compare_final.set_index("模型")

        st.markdown("#### R² 对比")
        st.bar_chart(chart_df[["R²"]])

        col_a, col_b = st.columns(2)

        with col_a:
            st.markdown("#### MAE 对比")
            st.bar_chart(chart_df[["MAE"]])

        with col_b:
            st.markdown("#### RMSE 对比")
            st.bar_chart(chart_df[["RMSE"]])

        st.markdown("### 3. 模型选择结论")

        best_r2_model = model_compare_final.loc[
            model_compare_final["R²"].idxmax(), "模型"
        ]

        best_mae_model = model_compare_final.loc[
            model_compare_final["MAE"].idxmin(), "模型"
        ]

        best_rmse_model = model_compare_final.loc[
            model_compare_final["RMSE"].idxmin(), "模型"
        ]

        conclusion_col1, conclusion_col2, conclusion_col3 = st.columns(3)

        conclusion_col1.metric("R² 最优模型", best_r2_model)
        conclusion_col2.metric("MAE 最优模型", best_mae_model)
        conclusion_col3.metric("RMSE 最优模型", best_rmse_model)

        st.success(
            "综合比较结果显示，原始 LightGBM 在 R² 和 RMSE 上表现最好，"
            "说明其整体解释能力和对大误差的控制能力更强，因此本系统最终选择原始 LightGBM 作为主模型。"
        )

        st.info(
            "LightGBM + log 模型的 MAE 最低，说明 log 变换可以降低平均预测误差；"
            "但其 R² 略低、RMSE 略高，说明对高费用样本的误差控制不如原始 LightGBM。"
            "因此，log 变换模型作为补充优化实验，而不替代最终主模型。"
        )
        st.divider()

    st.info(
        "说明：本系统为课程项目演示，预测结果基于公开数据集和机器学习模型，"
        "仅用于学习展示，不构成真实保险定价、承保决策或医疗建议。"
    )
