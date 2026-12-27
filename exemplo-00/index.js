import tf from '@tensorflow/tfjs-node';

async function trainModel(inputXs, outputYs) {
    const model = tf.sequential();

    //Primeira camada da rede:
    // entrada de 7 posições (idade normalizada + 3 cores + 3 localizações)

    // 80 neuronios = aqui coloquei tudo isso, pq tem pouca base de treino
    // quanto mais neuronios, mais complexidade a rede pode aprender
    //e consequentemente, mais processamento ela vai usar

    // A ReLU age como um filtro:
    // É como se ela deixasse somente os dados interessantes seguirem viagem na rede
    // Se a informação chegou nesse neuronio é positiva, passa pra frente!
    // se for zero ou negativa, pode jogar fora, não vai servir pra nada
    model.add(tf.layers.dense({inputShape: [7], units: 80, activation: 'relu' }));

    //Saída: 3 neuronios
    // um para cada categoria (premium, medium, basic)
    // activation: 'softmax' = faz com que a saída seja uma probabilidades
    model.add(tf.layers.dense({ units: 3, activation: 'softmax' }));

    // Compilando o modelo:
    // optimizer: 'adam' = algoritmo de otimização (adam é um dos mais populares Adpative Moment Estimation, que ajusta a taxa de aprendizado automaticamente)
    // loss: 'categoricalCrossentropy' = função de perda para classificação (categoricalCrossentropy é uma função de perda para classificação multiclasse)
    // Ele compara o que o modelo "acha" (os scores de cada categoria)
    // com a resposta certa
    // a categoria premium será sempre [1, 0, 0]
    
    // quanto mais distante da previsão do modelo da resposta correta
    // maior o erro (loss)
    // Exemplo classico: classificação de imagens, recomendação, categorização de usuário
    // qualquer coisa em que a resposta correta é apenas uma das varias possibilidades
    model.compile({
        optimizer: 'adam', 
        loss: 'categoricalCrossentropy',
        metrics: ['accuracy']
    });

    // Treinando o modelo:
    // verbose: 0 = desabilita o log interno ( e só usa o callback)
    //epochs: 100 = qtd de vezes que vai rodar no dataset de treino
    //shuffle: true = embaralha o dataset para evitar viés
    await model.fit(
        inputXs,
        outputYs,
        { 
            verbose: 0,
            epochs: 100,
            shuffle: true,
            callbacks: {
                onEpochEnd: (epoch, logs) => {
                    console.log(`Epoch ${epoch} - Loss: ${logs.loss} - Accuracy: ${logs.accuracy}`);
                }
            }
        }
    );
    return model;

}

async function predict(model, pessoaTensorNormalizado) {
    // Transformando o tensor em um array
    const tfInput  = tf.tensor2d(pessoaTensorNormalizado);

    // Fazendo a previsão (será um vetor de 3 probabilidades))
    const pred = model.predict(tfInput);

    const predArray = await pred.array();

    return predArray[0].map((prob, index) => ({prob, index}));
    console.log(predArray);
}


// Exemplo de pessoas para treino (cada pessoa com idade, cor e localização)
// const pessoas = [
//     { nome: "Erick", idade: 30, cor: "azul", localizacao: "São Paulo" },
//     { nome: "Ana", idade: 25, cor: "vermelho", localizacao: "Rio" },
//     { nome: "Carlos", idade: 40, cor: "verde", localizacao: "Curitiba" }
// ];

// Vetores de entrada com valores já normalizados e one-hot encoded
// Ordem: [idade_normalizada, azul, vermelho, verde, São Paulo, Rio, Curitiba]
// const tensorPessoas = [
//     [0.33, 1, 0, 0, 1, 0, 0], // Erick
//     [0, 0, 1, 0, 0, 1, 0],    // Ana
//     [1, 0, 0, 1, 0, 0, 1]     // Carlos
// ]

// Usamos apenas os dados numéricos, como a rede neural só entende números.
// tensorPessoasNormalizado corresponde ao dataset de entrada do modelo.
const tensorPessoasNormalizado = [
    [0.33, 1, 0, 0, 1, 0, 0], // Erick
    [0, 0, 1, 0, 0, 1, 0],    // Ana
    [1, 0, 0, 1, 0, 0, 1]     // Carlos
]

// Labels das categorias a serem previstas (one-hot encoded)
// [premium, medium, basic]
const labelsNomes = ["premium", "medium", "basic"]; // Ordem dos labels
const tensorLabels = [
    [1, 0, 0], // premium - Erick
    [0, 1, 0], // medium - Ana
    [0, 0, 1]  // basic - Carlos
];

// Criamos tensores de entrada (xs) e saída (ys) para treinar o modelo
const inputXs = tf.tensor2d(tensorPessoasNormalizado)
const outputYs = tf.tensor2d(tensorLabels)


const model = await trainModel(inputXs, outputYs);  

const pessoa = { nome: "zé", idade: 28, cor: "verde", localizacao: "Curitiba" };

// Normalizando a idade da pessoa usando o mesmo padrão
// Exemplo: idade_min = 25, idade_max = 40, então idade_normalizada = (28 - 25) / (40 - 25) = 0.2
const pessoaTensorNormalizado = [
    [
        0.2, // Idade normalizada
        1, // Azul
        0, // Vermelho
        0, // Verde
        1, // São Paulo
        0, // Rio
        0 // Curitiba
    ]
]
const previsao = await predict(model, pessoaTensorNormalizado);
const results = previsao
  .sort((a, b) => b.prob - a.prob) // Ordena por probabilidade decrescente'
  .map(p => `\t${labelsNomes[p.index]} (${(p.prob * 100).toFixed(2)}%)`)
  .join('\n'); // Junta as probabilidades em uma única string
console.log(results);


