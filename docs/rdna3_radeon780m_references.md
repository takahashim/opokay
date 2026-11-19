# Ryzen 7 8745H / Radeon 780M（RDNA3）開発・最適化資料集

更新日: 2026-11-19（同日にリンクと説明を確認して修正、8節と9節を追加）

## 目的と対象

Ryzen 7 8745H搭載機の **Radeon 780M** を、主として **Vulkan / Mesa RADV** を経由して利用し、LLM推論向けのGPUカーネル（GEMM、GEMV、attentionなど）を実装・最適化するためのリファレンス集。

想定環境（ユーザーの実機情報）:

- GPU: Radeon 780M、RDNA3、12 CU
- ISAファミリ: **GFX11**、一般に `gfx1103` として扱われる780M系
- ドライバ: Mesa **RADV**
- wavefront: wave32 / wave64（実際に選択されるサイズはシェーダやドライバに依存）
- Vulkan: `VK_KHR_cooperative_matrix`（実機で確認済み: 16x16x16、f16 と int8 / uint8。HISTORY 8.33、8.46）

> **注意:** 同じ「Radeon 780M」でも搭載SoC、BIOS、メモリ速度、電力制限、Mesaバージョンにより性能や利用可能機能が変わる。また、製品ページでは **8745H** と **8745HS** を混同しないこと。以下の技術資料の中心はCPU型番ではなくRDNA3/GFX11とする。

## 1. まず読むべき公式仕様書

| 資料 | 内容と用途 |
|---|---|
| [AMD RDNA3 Shader ISA Reference Guide (PDF)](https://gpuopen.com/download/rdna3-shader-instruction-set-architecture-feb-2023.pdf) | **最重要。** 609ページ。VGPR / SGPR、命令形式、LDS、メモリ命令と待ちカウンタ（5.6節）、wavefront、DOT / WMMA命令、wave32の2命令同時発行（7.6節）。リンクはGPUOpenの配布元（amd.comの旧URLはdocs.amd.comの閲覧ポータルに転送され、PDFを直接取得できない）。 |
| [AMD GPU Architecture Programming Documentation](https://gpuopen.com/amd-gpu-architecture-programming-documentation/) | 世代別ISA（RDNA 1〜4、CDNA 1〜5）のPDFの一覧。ほかにRDNA3のMESファームウェアの資料、機械可読ISA、Radeon GPU Analyzerへの入口。 |
| [AMD Machine-readable GPU ISA](https://gpuopen.com/machine-readable-isa/) | ISAの命令、オペランド、エンコーディングのXMLと、それを読むC++のIsaDecoder（[GPUOpen-Tools/isa_spec_manager](https://github.com/GPUOpen-Tools/isa_spec_manager)）。RDNA 3を含む。レイテンシなどの時間の情報はない。 |
| [LLVM AMDGPU Backend User Guide](https://llvm.org/docs/AMDGPUUsage.html) | `gfx1103`（GFX11 / RDNA 3のAPU。製品名の欄は「TBA」で780Mとは書かれていない）、ターゲット機能、アドレス空間、intrinsics。RADVの既定はACOで、LLVMの生成経路とは別。 |
| [AMD GPU Specifications (ROCm)](https://rocm.docs.amd.com/en/latest/reference/gpu-specs.html) | CU、wavefront、LDS、キャッシュ、VGPR / SGPRファイルの大きさの表。780Mの行がある（Ryzen 7 7840Uなどの行。8745Hの行はない）。値は8節。 |

ISA資料は**命令が何をするか**を理解するための基本資料であり、780M専用の完全な実測レイテンシ表・性能モデルではない。

## 2. WMMAとGPU最適化の公式解説

| 資料 | 着目点 |
|---|---|
| [How to accelerate AI applications on RDNA 3 using WMMA](https://gpuopen.com/learn/wmma_on_rdna3/) | RDNA3 WMMAのタイル（16x16のみ）、laneごとの行列要素配置、A/Bフラグメント複製、型ごとの理論上の演算数（8節）。 |
| [AMD Matrix Instruction Calculator](https://github.com/ROCm/amd_matrix_instruction_calculator) | 行列演算命令（MFMA、WMMA）について、各lane / レジスタがどの行列要素を保持するか、命令のスループットとレジスタの使用量を出すPythonのツール。`gfx1103` に対応。 |
| [RDNA Performance Guide](https://gpuopen.com/learn/rdna-performance-guide/) | 主にゲーム向けの指針。compute に関わるのは、workgroupを64の倍数に、LDSのバンク衝突（vec4の配列の読み込みは8重）、超越関数は4分の1の速さ、VGPRを減らす工夫。occupancyの数値や整数演算のコストは無い。 |
| [Occupancy explained](https://gpuopen.com/learn/occupancy-explained/) | VGPR使用量・LDS・workgroupサイズ・バリアと同時実行wave数の関係、読み込みの待ちを他のwaveが埋める仕組み。数値は8節。 |
| [Radeon GPU Analyzer](https://gpuopen.com/rga/) | AMDのドライバのコンパイラでシェーダをオフラインでコンパイルし、ISAを見るツール。RADV（ACO）が生成するISAは別物で、`RADV_DEBUG=shaders,shaderstats` で見る。 |

### wave32 / wave64について

- RDNA3はwave32とwave64をサポートする。**「wave64対応」≠「wave64の方が高速」**。
- RDNA3 WMMAのA/B入力は、wave32の場合でもlane 0–15と16–31の間で複製を必要とする。wave64には追加の配置上の規則がある。詳細はAMDのWMMA解説とRADVのloweringコードを参照する。
- waveサイズ、タイルサイズ、VGPR使用量、occupancy、LDS使用量を組み合わせて実測比較する。

## 3. Vulkan / RADVの実装リファレンス

| ソース | 読む目的 |
|---|---|
| [Mesa: radv_nir_lower_cooperative_matrix.c](https://gitlab.freedesktop.org/mesa/mesa/-/blob/main/src/amd/vulkan/nir/radv_nir_lower_cooperative_matrix.c) | **最重要。** `VK_KHR_cooperative_matrix` の行列表現をAMD GPU向けにlowering。GFX11ではAとBをlane 0..15から16..31（wave64では32..47、48..63にも）へ複製する。積和は `nir_cmat_muladd_amd` になる。 |
| [Mesa: nir_lower_cooperative_matrix.c](https://gitlab.freedesktop.org/mesa/mesa/-/blob/main/src/compiler/nir/nir_lower_cooperative_matrix.c) | 大きさが自由な行列の演算を、ドライバが扱える大きさの行列に分ける汎用のパス（2025年に追加）。 |
| [Mesa Git repository](https://gitlab.freedesktop.org/mesa/mesa) | RADV、NIR、ACOの最新版および変更履歴。上記ミラーと差異がある場合はここを優先。 |
| [Mesa: radv_shader.c](https://gitlab.freedesktop.org/mesa/mesa/-/blob/main/src/amd/vulkan/radv_shader.c) | シェーダコンパイルパイプラインでのcooperative matrix処理の位置: ここで `nir_lower_cooperative_matrix_flexible_dimensions` と `radv_nir_lower_cooperative_matrix` を呼び、computeの既定のwaveサイズ（`cs_wave_size`）も選ぶ。`radv_pipeline.c` は後段の `radv_nir_opt_cooperative_matrix` を呼ぶだけ。mainの版なので関数の位置は変わりうる。 |
| [LLVM AMDGPU backend](https://github.com/llvm/llvm-project/tree/main/llvm/lib/Target/AMDGPU) | 命令選択・ターゲット定義・レジスタなどを深く追う。RADVがACOを使う場合、直接の生成経路とは区別。 |

**読む順序:** Vulkan shader → SPIR-V → NIR → RADVのcooperative-matrix lowering → ACO/LLVMの命令生成 → 実際のRDNA3 ISA。

注意すべき点は、**Vulkanのcooperative matrixはAPI抽象**であり、AMDの **WMMAはGPU命令** ということ。`VK_KHR_cooperative_matrix` 対応が、あらゆる型・タイルでWMMA命令を必ず使うことを意味するわけではない。対象のMesa版と生成ISAで確認する。

## 4. サンプル・ベンチマーク・参考実装

| リポジトリ / 解説 | 用途 |
|---|---|
| [jeffbolznv/vk_cooperative_matrix_perf](https://github.com/jeffbolznv/vk_cooperative_matrix_perf) | Vulkan cooperative matrixのベンチマーク（対応する大きさと精度を照会し、テラFLOPSを出す）。READMEは「NVIDIA Turing以降が必要」としており、AMDの結果は無い。RADVで動くかは未確認。 |
| [Khronos Vulkan Tutorial: Cooperative Matrices](https://github.com/KhronosGroup/Vulkan-Tutorial/blob/main/en/Advanced_Vulkan_Compute/09_Specialized_Math/02_cooperative_matrices.adoc) | `VK_KHR_cooperative_matrix` の使い方の概説と対応する行列構成の照会。オフセットの単位の説明に食い違いがあり、コード片にはそのままではコンパイルできない箇所がある。細部は仕様で確かめる。 |
| [VK_KHR_cooperative_matrix（仕様のリファレンスページ）](https://registry.khronos.org/vulkan/specs/latest/man/html/VK_KHR_cooperative_matrix.html)、[GLSL_KHR_cooperative_matrix](https://github.com/KhronosGroup/GLSL/blob/main/extensions/khr/GLSL_KHR_cooperative_matrix.txt) | 拡張の仕様とGLSLの書き方。[proposal](https://github.com/KhronosGroup/Vulkan-Docs/blob/main/proposals/VK_KHR_cooperative_matrix.adoc) は51行でNVの拡張を参照するだけで、設計の背景は書かれていない。 |
| [llama.cpp: ggml-vulkan](https://github.com/ggml-org/llama.cpp/tree/master/ggml/src/ggml-vulkan) | 実用LLMバックエンドの参照実装。量子化、GEMM/GEMV、シェーダ選択など。 |
| llama.cpp: [mul_mm.comp](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-vulkan/vulkan-shaders/mul_mm.comp)、[mul_mm_cm2.comp](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-vulkan/vulkan-shaders/mul_mm_cm2.comp)、[mul_mmq_cm1.comp](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-vulkan/vulkan-shaders/mul_mmq_cm1.comp) | cooperative matrixを実際に使う行列積のシェーダ（f16、int8）。`feature-tests/coopmat.comp` は `main` が空の7行で、コンパイラが拡張を扱えるかのビルド時の検査（使い方の例ではない）。 |
| [rocWMMA（ROCm/rocm-libraries）](https://github.com/ROCm/rocm-libraries/tree/develop/projects/rocwmma) | HIP/ROCm側のWMMA実装からフラグメント配置やアルゴリズムを学ぶ。もとの `ROCm/rocWMMA` は廃止されここへ移った。対応の一覧は gfx1100 / 1101 / 1102 / 1151 などで、780M（gfx1103）は入っていない。 |
| [ROCm/amd_matrix_instruction_calculator](https://github.com/ROCm/amd_matrix_instruction_calculator) | 行列命令の構造を理解する補助ツール。 |

**移植性の注意:** rocWMMAなどHIP/ROCmの例は780M + RADVでは動かない（780Mは対応の一覧にも無い）。Vulkanでの実装は別途必要。llama.cpp側のシェーダやビルドオプションも継続的に変更されるため、コードを参照する際はコミットを固定する。

## 5. 実機で確認すること

### ハードウェア・ドライバ

```sh
lspci -nnk | grep -A4 -Ei 'vga|display|3d'
vulkaninfo --summary
vulkaninfo | grep -i -E 'cooperativeMatrix|subgroupSize|driverName|deviceName' 
```

これらの出力は環境や`vulkaninfo`のバージョンにより表示形式が変わる。`VK_KHR_cooperative_matrix` の拡張名が見えるだけでは不十分で、**featureが有効にできるか**、**利用できる行列構成**を列挙する必要がある。

- `VkPhysicalDeviceCooperativeMatrixFeaturesKHR`
- `vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR`
- `VkCooperativeMatrixPropertiesKHR` 内の `MSize` / `NSize` / `KSize`、A/B/C/Result型、`scope`
- `VkPhysicalDeviceSubgroupProperties`、必要に応じてsubgroup-size-control関連の機能と制約

`vulkaninfo`にも列挙処理がある: [Khronos Vulkan-Tools](https://github.com/KhronosGroup/Vulkan-Tools/blob/main/vulkaninfo/vulkaninfo.cpp)。

### マイクロベンチマーク項目

| 項目 | 変えるパラメータ | 測る指標 |
|---|---|---|
| GEMM（prefill相当） | M/N/K、タイル、FP16、cooperative matrixの有無 | 時間、実効FLOPS、使用帯域 |
| GEMV（decode相当） | 行列サイズ、量子化方式、wave数、reduction | tokenあたり時間、GB/s |
| Attention | sequence長、head数、LDS、subgroup処理 | カーネル時間、メモリ転送量 |
| dispatch overhead | dispatch数、処理サイズ、同期方法 | 1回あたりレイテンシ |
| wave / occupancy | wave32/64、VGPR/LDS使用量、workgroup | 実行時間、実行wave数、occupancy |

**780Mの特性:** CPUと共有するメインメモリ帯域と電力・熱制約が性能に強く影響する。したがって、GEMMでWMMAを高速化することと、バッチ1 decodeのtoken/sを最大化することは別課題。decodeが帯域律速なら、量子化データの効率的なロードや非効率な中間バッファの削減が効く可能性が高い。

## 6. 推奨する作業順

1. **環境を固定:** GPU、BIOS、RAM速度、電力上限、Mesa/RADV、Vulkan、コンパイラのバージョンを記録する。
2. **機能を列挙:** cooperative matrixの対応M/N/K、型、scopeとsubgroup関連機能を保存する。
3. **ベースラインを取得:** `vk_cooperative_matrix_perf` でGEMM、llama.cpp Vulkanで実用負荷を測る。
4. **命令を観察:** AMD ISA資料とRADV loweringを照合し、シェーダが実際に生成するISAを調べる。
5. **カーネル単位で比較:** cooperative matrix版と通常compute版で、GEMMとGEMVを分けて比較する。
6. **反復最適化:** wave32/64、タイル、LDS、レジスタ使用量、量子化展開位置、dispatch頻度を一つずつ変更する。
7. **評価結果を保存:** correctness、レイテンシ分布、実効帯域、電力・温度、利用したソースのコミットIDをセットで記録する。

## 7. 最重要リンク（短縮リスト）

1. [AMD RDNA3 ISA PDF](https://gpuopen.com/download/rdna3-shader-instruction-set-architecture-feb-2023.pdf)
2. [AMD WMMA on RDNA3](https://gpuopen.com/learn/wmma_on_rdna3/)
3. [AMD Matrix Instruction Calculator](https://github.com/ROCm/amd_matrix_instruction_calculator)
4. [Mesa RADV cooperative matrix lowering](https://gitlab.freedesktop.org/mesa/mesa/-/blob/main/src/amd/vulkan/nir/radv_nir_lower_cooperative_matrix.c)
5. [Vulkan cooperative matrix benchmark](https://github.com/jeffbolznv/vk_cooperative_matrix_perf)
6. [llama.cpp Vulkan backend](https://github.com/ggml-org/llama.cpp/tree/master/ggml/src/ggml-vulkan)

7. [AMD GPU Specifications (ROCm)](https://rocm.docs.amd.com/en/latest/reference/gpu-specs.html)、[Occupancy explained](https://gpuopen.com/learn/occupancy-explained/)（780Mの数値と、同時に動くwaveの数の考え方）

## 8. 資料から分かる780Mの数値

リンク先から読み取った値（2026-11-19に確認）。「推定」は資料に780Mの値が無く、他の機種の値から割り出したもの。

| 項目 | 値 | 出典 |
|---|---|---|
| CU | 12 | ROCmの仕様表（Radeon 780Mの行） |
| LDS | 128 KiB（WGPごと。64バンク x 512エントリ x 4バイト。1つのworkgroupは64 kBまで） | ROCmの仕様表、ISA 1.2.2.1 |
| L2 / Graphics L1 / L0ベクトル / L0スカラ | 2 MiB / 256 KiB / 32 KiB / 16 KiB | ROCmの仕様表 |
| VGPRファイル / SGPRファイル | 512 KiB / 32 KiB（RX 7900 XTXは768 KiB / 32 KiB） | ROCmの仕様表 |
| waveあたりのレジスタ | VGPR 256本まで、SGPR 106本 | ISA 3章 |
| SIMDあたりのwaveの枠 | 16 | Occupancy explained（RDNA 2以降） |
| SIMDあたりのVGPR | 1,024（wave64のwaveは2本分を使うので512本分。MesaのACOがNAVI31 / 32以外のGFX11にこの値を使う。RX 7900 XTXは1,536） | Mesa `src/amd/compiler/aco_ir.cpp`（25.2.8）、Occupancy explained |
| SIMDの数 | 24（CUあたり2。RX 7900 XTXは96 CUで192 SIMD、WGPあたり4 SIMD） | Mesa `aco_ir.cpp`（`simd_per_cu` = 2）、Occupancy explained |
| ドライバ（ACO）の割り当ての見積もり | wave64のVGPRは128本まで、割り当ては8本刻み。CUあたりのLDSは64 KiB。workgroupはCUに丸ごと載る数だけ: 4 waveのworkgroupはVGPR 81〜128本でCUに2つ、80本以下で3つ | Mesa `aco_ir.cpp`、`aco_live_var_analysis.cpp`（`max_suitable_waves`） |
| wave64 | 1命令を2サイクルで実行。2命令の同時発行（VOPD）はwave32だけで、f32のFMAや加減乗などが対象（int8の内積は対象外） | Occupancy explained、ISA 7.6 |
| バリア | SIMDの組あたり同時に16個まで追える。workgroupは1つのWGPにまとめて割り当てられる | Occupancy explained |
| 理論上の演算数（1クロック、1 CUあたり） | FP16 512、BF16 512、IU8 512、IU4 1,024（表はRX 7900 XTXのもの。WMMAは内部でDOT命令を使う） | WMMAの解説、ISA |
| 待ちカウンタ | ベクトルの読み込みはVMcnt、LDSとスカラの読み込みはLGKMcntを共有。同じ種類の中ではおおむね発行順に返る | ISA 5.6 |

opokayでの実測との対応（DESIGN §1.1、HISTORY 8.36、8.46、8.59）: int8の内積は単体で15.1 TOPS、行列コアのint8は13.9 TOPSで、どちらもIU8の理論値（12 CU x 512演算 / クロック）の水準。IU4の命令（`V_DOT8_I32_IU4`、`V_WMMA_I32_16X16X16_IU4`）はVulkan / WGSLから出せない。

## 9. リンクの確認の記録（2026-11-19）

- 内容を読めたもの: GPUOpenの資料集、機械可読ISA、LLVMのユーザーガイド（先頭の約2割）、ROCmの仕様表、WMMAの解説、Matrix Instruction Calculator、RDNA Performance Guide、Occupancy explained、vk_cooperative_matrix_perf、Khronosのチュートリアルとproposal、llama.cppのディレクトリとシェーダ、rocWMMA、vulkaninfo（`GpuDumpCooperativeMatrix` がある）、ISAのPDF（GPUOpenの配布元から取得、609ページ）、Mesaの2つのソース（本家のGitLabから取得）。
- 直したリンク: ISAのPDF（amd.comの旧URLはポータルへ転送される）、Mesaの2ファイル（fossiesは自動取得を401で拒否する。ブラウザで見られるかは未確認）、`radv_pipeline.c` のミラー（その版にはloweringの呼び出しもwaveサイズの選択も無かった）、Radeon GPU Analyzer（資料集と同じURLだった）、rocWMMA（移転）、proposal（仕様のページを主に）、`coopmat.comp`（実際に使うシェーダを主に）。
- 中身を確かめていないもの: LLVMのバックエンドのソースツリー、Mesaのリポジトリのトップ（どちらも存在するだけの入口）。

---

### 資料の位置づけ

この文書は **一次資料・ソースコードへの案内と検証計画** であり、780M実機でのベンチマーク結果ではない。実機での計測はHISTORY.md（8.36のGPUの特性、8.46の行列コアのint8、8.59の行列積の内訳）とDESIGN.md §1.1にある。命令ごとのレイテンシはどの資料にも載っていない。
