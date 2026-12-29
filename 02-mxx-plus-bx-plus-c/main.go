package main

import (
	"fmt"
	"math"
)

func main() {
	// Projeto: fornecer resultados (labels) e entradas (features) de uma função f(x) 2x²+1 para uma
	// função do tipo h(x) = mx+n, e determinar os valores de m e b para um custo geral (e mínimo) q passe perto do y esperado.

	// Utilizado:
	// Gradiente Descendente com uma Variável.
	// C(m,b) = 1/(2*Na) * Somatorio de i=1 até Na de (h(x) - yi)², com h(x) = mx + b
	// Derivadas dC/dm e dC/db

	labels := []float64{-6, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 8, 10, 12}
	features := []float64{73, 33, 19, 9, 3, 1, 3, 9, 19, 33, 51, 73, 129, 201, 289}
	Na := len(labels)
	m := float64(0)           // arbitrary
	b := float64(0)           // arbitrary
	c := float64(0)           // arbitrary
	alpha := math.Pow(10, -4) // learning rate "4 decimals convergence"
	custoNovo := float64(0)
	custo := float64(0)
	fmt.Println("Entradas: ", labels)
	fmt.Println("Saídas: ", features)
	fmt.Println("Na: ", Na)
	fmt.Println("alpha: ", alpha)

	for i := 0; i < 100000; i++ {

		somatorioCusto := float64(0)
		for i := 0; i < Na; i++ {
			sum := m*labels[i]*labels[i] + b*labels[i] + c - features[i]
			somatorioCusto = somatorioCusto + math.Pow(float64(sum), 2)
		}
		custoNovo = somatorioCusto / float64(2*Na)

		//Gradiente da funcao custo pra duas variaveis

		somatorioM := float64(0)
		somatorioB := float64(0)
		somatorioC := float64(0)

		for i := 0; i < Na; i++ {
			erro := m*labels[i]*labels[i] + b*labels[i] + c - features[i]
			somatorioM += erro * labels[i] * labels[i]
			somatorioB += erro * labels[i]
			somatorioC += erro
		}

		custoDelM := somatorioM / float64(Na)
		custoDelB := somatorioB / float64(Na)
		custoDelC := somatorioC / float64(Na)
		// Atualiza os valores de m, b e c com base nos gradientes
		m = m - alpha*custoDelM
		b = b - alpha*custoDelB
		c = c - alpha*custoDelC

		// Verifica se o módulo é menor que 0.0001
		if math.Abs(custoNovo-custo) <= alpha {
			fmt.Println("b = ", b)
			fmt.Println("m = ", m)
			fmt.Println("c = ", c)
			fmt.Println("C(m,b) = ", custoNovo)
			fmt.Println("O loop rodou: ", i+1, " vezes")
			break
		}
		custo = custoNovo
	}
	/*var xValue float64
	_, err := fmt.Scan(&xValue)
	if err != nil {
		fmt.Println("Digite um número válido")
		return
	}*/

	res := 8*8*m + b*8 + c // o correto é 129, essa solução crava 128.8.
	// É uma coincidencia, a reta passa em 2 pontos na parabola, e um deles é exatamente o 8 kkkkk
	fmt.Printf("O resultado para x = %d é: %f\n", 8, res)

	res = 15*15*m + b*15 + c // o correto é 451, essa solução crava 452.3.
	fmt.Printf("O resultado para x = %d é: %f\n", 15, res)
	// underfitting: a função original é 2x²+1,
	// nosso custo é calculado com h(x) = mx+b, ele nao é capaz de inferir com perfeição o comportamento quadrático.
	// nossa amostra vai de [1,10], 15 faz com que ela nn tenha referencia alguma.

	res = 20*20*m + b*20 + c // o correto é 801, essa solução crava 803.8
	fmt.Printf("O resultado para x = %d é: %f\n", 20, res)
	//proximo passo: modo estocastico, mini-batchs

}
