from .dados import carregar_csv, preprocessar, separar_teste, runs_treino_validacao, normalizar, CLASSES
from .exploracao import analise_exploratoria
from .selecao import (kruskal_wallis, ranking_kruskal_wallis, curva_roc, auc, ranking_roc_auc,
                      correlacao, selecionar_features)
from .reducao import pca, variancia_explicada, criterio_kaiser, grafico_scree, projetar_pca, lda, grafico_projecao
from .registo import secao
from .experiencias import reduzir, correr_experiencia, correr_grelha, grafico_grelha
from .metricas import matriz_confusao, metricas_por_classe, roc_auc_macro, avaliar
from .classificadores.minima_distancia import treinar_mdc, discriminantes_mdc, prever_mdc
from .classificadores.fisher_lda import treinar_fisher_binario, treinar_fisher, prever_fisher
from .classificadores.bayes import treinar_bayes, pdf_gaussiana, prever_bayes
from .classificadores.knn import treinar_knn, vizinhos, votar, prever_knn, procurar_k, grafico_k
from .classificadores.svm import (simplifiedSMO, kernel, treinar_svm_binario, decisao_svm_binario, treinar_svm,
                                  prever_svm, procurar_svm, grafico_mapa_erro, grafico_erro_C)
from .classificadores.arvore import (entropia, melhor_divisao, treinar_arvore, prever_arvore, texto_arvore,
                                     procurar_profundidade, grafico_profundidade)
from .classificadores.adaboost import (treinar_stump, prever_stump, treinar_adaboost, prever_adaboost,
                                       procurar_n_learners, grafico_n_learners)
from .classificadores.random_forest import (treinar_random_forest, prever_random_forest, procurar_n_arvores,
                                            grafico_n_arvores)
from .teste import (melhores_configuracoes, avaliar_teste, avaliar_teste_todos, imprimir_por_classe,
                    grafico_matriz_confusao, grafico_teste)
from .analise_erros import (risco_latente, limiares_latentes, prever_latente, teto_desempenho, erros_vs_distancia,
                            erros_vs_em_falta, erros_comuns, comparar_erradas, grafico_latente,
                            grafico_erros_scatter)