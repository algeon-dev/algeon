// Categorical slots (validated light/dark pairs); the 6th group folds into gray.
export const GROUP_COLORS: Record<string, {light: string; dark: string}> = {
  'Transformer core & lineage': {light: '#2a78d6', dark: '#59c2ff'},
  'Neural machine translation': {light: '#1baf7a', dark: '#95e6cb'},
  'BERT & pretraining': {light: '#eda100', dark: '#ffb454'},
  'Vision & scaled training': {light: '#008300', dark: '#aad94c'},
  'Self-attention applications': {light: '#4a3aa7', dark: '#d2a6ff'},
  Other: {light: '#8a8880', dark: '#8b95a3'},
};
