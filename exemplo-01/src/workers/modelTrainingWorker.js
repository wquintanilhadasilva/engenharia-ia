/**
 * Worker de treinamento do modelo de recomendação.
 *
 * Este arquivo prepara os dados de usuários e produtos para o TensorFlow.js.
 * O fluxo atual está organizado nas etapas abaixo.
 *
 * Etapa 1 — Inicialização
 * 1. Carrega o TensorFlow.js e as constantes de eventos do worker.
 * 2. Cria um contexto global vazio, que depois guardará os dados preparados.
 * 3. Define a função normalize, que converte um valor para a faixa de 0 a 1
 *    usando o mínimo e o máximo daquele atributo.
 *
 * Etapa 2 — Recebimento do pedido de treino
 * 1. A thread principal envia a ação trainModel junto com a lista de usuários.
 * 2. O worker avisa o progresso inicial e chama trainModel.
 *
 * Etapa 3 — Carga do catálogo
 * 1. Busca /data/products.json.
 * 2. Converte a resposta para uma lista de produtos.
 *
 * Etapa 4 — Montagem do contexto em makeContext
 * 1. Coleta todas as idades dos usuários e todos os preços do catálogo.
 * 2. Calcula a menor e a maior idade, e o menor e o maior preço.
 *    Esses limites serão usados depois na normalização.
 * 3. Extrai as cores e as categorias sem repetição.
 * 4. Cria índices de cores e categorias, para consultar a posição de cada valor.
 * 5. Percorre as compras de cada usuário e, para cada produto:
 *    - soma as idades de quem comprou, em ageSums;
 *    - conta quantas compras aquele produto teve, em ageCounts.
 * 6. Para cada produto do catálogo, calcula a média de idade dos compradores.
 *    Se ninguém comprou o produto, usa a idade do meio entre minAge e maxAge.
 * 7. Normaliza essa média com minAge e maxAge, gerando productAvgAgeNorm.
 * 8. Devolve o contexto com catálogo, usuários, índices, limites de idade e preço,
 *    quantidade de categorias e cores, e o número de dimensões do vetor de entrada.
 *
 * Etapa 5 — Comunicação com a interface
 * 1. Envia um log de treino para a tela.
 * 2. Depois de um intervalo, marca o progresso como 100% e avisa que o treino terminou.
 *
 * Etapa 6 — Recomendação
 * 1. Quando a thread principal pede recommend, o worker recebe o usuário.
 * 2. A geração das recomendações ainda será ligada ao contexto e ao modelo treinado.
 */
import 'https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js';
import { workerEvents } from '../events/constants.js';

console.log('Model training worker initialized');
let _globalCtx = {};

// Normalização de valores
// Se o max for igual a min, retorna 1, para evitar divisão por zero
// Se o max for diferente de min, retorna o valor normalizado
// exemplo: price = 100, min = 0, max = 100 retorna 1
const normalize = (value, min, max) => (value - min) / ((max - min) || 1);

function makeContext(catalog, users) {

    //Pega todas as idades
    const ages = users.map(user => user.age);

    //Pega os preços
    const prices = catalog.map(product => product.price);

    // Identifica a maior idade
    const maxAge = Math.max(...ages);
    // Identifica a menor idade
    const minAge = Math.min(...ages);

    // Identifica o maior preço
    const maxPrice = Math.max(...prices);
    // Identifica o menor preço
    const minPrice = Math.min(...prices);

    // Identifica as cores, sem replicação
    const colors = [...new Set(catalog.map(product => product.color))];

    // Identifica as categorias, sem replicação
    const categories = [...new Set(catalog.map(product => product.category))];


    // Indexa os dados de forma que seja possível acessar os dados de forma rápida
    // Cores
    const colorIndex = Object.entries(
        colors.map((color, index) => {
            return [color, index];
    }));

    const categoriesIndex  = Object.entries(
        categories.map((category, index) => {
            return [category, index];
    }));

    // Computar a média de idade dos compradores por produto, ajuda a personalizar
    const midAge = (minAge + maxAge) / 2;
    const ageSums = {};
    const ageCounts = {};

    // Itera sobre os usuários
    users.forEach(user => {
        user.purchases.forEach(p => {
            ageSums[p.name] = (ageSums[p.name] || 0) + user.age;
            ageCounts[p.name] = (ageCounts[p.name] || 0) + 1;
        })
    });

    const productAvgAgeNorm = Object.fromEntries(
        catalog.map(product => {
            // Identifica a média de idade das pessoas que compraram o produto
            const avg = ageCounts[product.name] ? 
                ageSums[product.name] / ageCounts[product.name] : 
                midAge;
                return [product.name, normalize(avg, minAge, maxAge)];
        })
    );

    return {
        catalog,
        users,
        colorIndex,
        categoriesIndex,
        minAge,
        maxAge,
        minPrice,
        maxPrice,
        numCategories: categories.length,
        numColors: colors.length,
        // price + age + category + color
        dimentions: 2 + categories.length + colors.length
    }  
    
}

async function trainModel({ users }) {
    console.log('Training model with users:', users)
    postMessage({ type: workerEvents.progressUpdate, progress: { progress: 50 } });

     // carregando a base de produtos em memória
     const catalog = await (await fetch('/data/products.json')).json();

     // Cria o contexto com a base de produtos e usuários
     const context = makeContext(catalog, users);

     debugger

    postMessage({
        type: workerEvents.trainingLog,
        epoch: 1,
        loss: 1,
        accuracy: 1
    });

    setTimeout(() => {
        postMessage({ type: workerEvents.progressUpdate, progress: { progress: 100 } });
        postMessage({ type: workerEvents.trainingComplete });
    }, 1000);


}
function recommend(user, ctx) {
    console.log('will recommend for user:', user)
    // postMessage({
    //     type: workerEvents.recommend,
    //     user,
    //     recommendations: []
    // });
}


const handlers = {
    [workerEvents.trainModel]: trainModel,
    [workerEvents.recommend]: d => recommend(d.user, _globalCtx),
};

self.onmessage = e => {
    const { action, ...data } = e.data;
    if (handlers[action]) handlers[action](data);
};
